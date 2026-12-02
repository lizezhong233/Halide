#include "Halide.h"
#include <cstdio>

using namespace Halide;

#ifdef TEST_WITH_SERIALIZATION

#include <map>
#include <vector>

namespace {

bool same_scalar_metadata(const Parameter &a, const Parameter &b) {
    return Internal::equal(a.min_value(), b.min_value()) &&
           Internal::equal(a.max_value(), b.max_value()) &&
           Internal::equal(a.estimate(), b.estimate()) &&
           Internal::equal(a.default_value(), b.default_value());
}

// A pipeline whose Expr tree nests deeper than flatbuffers::Verifier's
// default max_depth (64), to make sure legitimate pipelines aren't rejected
// by the verifier that guards deserialize().
Pipeline make_deeply_nested_pipeline(Var x, Var y) {
    Expr e = x + y;
    for (int i = 0; i < 300; i++) {
        e = e + i * (x - y);
    }
    Func f("deeply_nested");
    f(x, y) = e;
    return Pipeline(f);
}

}  // namespace

int main() {
    Var x("x"), y("y");

    {
        Param<int> all("all"), none("none"), min_only("min_only"), max_only("max_only"), estimate_only("estimate_only");
        all.parameter().set_default_value(0);
        all.set_range(0, 100);
        all.set_estimate(4);
        all.set(12);
        min_only.set_min_value(0);
        max_only.set_max_value(100);
        estimate_only.set_estimate(4);

        for (const auto &p : {all, none, min_only, max_only, estimate_only}) {
            Func f;
            f() = p;
            std::vector<uint8_t> data;
            serialize_pipeline(Pipeline(f), data);
            const auto params = deserialize_parameters(data);
            const auto pipeline = deserialize_pipeline(data, {});
            const auto *var = pipeline.outputs()[0].value().as<Internal::Variable>();
            if (!var || !same_scalar_metadata(p.parameter(), var->param) ||
                !same_scalar_metadata(p.parameter(), params.at(p.name())) ||
                var->param.has_scalar_value() || params.at(p.name()).has_scalar_value()) {
                printf("Scalar metadata was not preserved for %s\n", p.name().c_str());
                return 1;
            }
        }

        // An estimate can be the only reference to another parameter or buffer.
        Buffer<int> bias(1, "bias");
        bias(0) = 5;
        Param<int> dependent("dependent");
        dependent.parameter().set_estimate(all + bias(Expr(0)));
        Func f;
        f() = dependent;
        std::vector<uint8_t> data;
        serialize_pipeline(Pipeline(f), data);
        auto params = deserialize_parameters(data);
        params.at(all.name()).set_scalar<int>(6);
        if (evaluate<int>(params.at(dependent.name()).estimate()) != 11) {
            printf("Expected the estimate to use the deserialized inputs\n");
            return 1;
        }

        Param<int> replacement(all.name(), 14);
        replacement.set_estimate(9);
        const auto rebound = deserialize_pipeline(data, {{all.name(), replacement.parameter()}});
        const auto *var = rebound.outputs()[0].value().as<Internal::Variable>();
        if (!var || evaluate<int>(var->param.estimate()) != 19 ||
            !is_const(replacement.parameter().estimate(), 9) || replacement.min_value().defined()) {
            printf("Expected the caller's parameter in the estimate\n");
            return 1;
        }
    }

    // A pipeline nested well past the verifier's default table-depth limit
    // round-trips through serialize/deserialize without error.
    {
        Pipeline pipeline = make_deeply_nested_pipeline(x, y);

        std::vector<uint8_t> data;
        std::map<std::string, Parameter> params;
        serialize_pipeline(pipeline, data, params);

        Pipeline deserialized = deserialize_pipeline(data, params);
        Buffer<int> result = deserialized.realize({4, 4});

        Buffer<int> expected = pipeline.realize({4, 4});
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 4; i++) {
                if (result(i, j) != expected(i, j)) {
                    printf("Mismatch at (%d, %d): expected %d, got %d\n",
                           i, j, expected(i, j), result(i, j));
                    return 1;
                }
            }
        }
    }

    // A prefetch of an ImageParam, which is an external parameter. Skipped on
    // HVX targets, which can't compile host-side prefetches (#9496).
    if (!get_jit_target_from_environment().has_feature(Target::HVX)) {
        ImageParam input(Int(32), 2, "input");
        Func f("f");
        f(x, y) = input(x, y) * 2;
        f.prefetch(input, y, y, 2);

        std::vector<uint8_t> data;
        std::map<std::string, Parameter> params;
        serialize_pipeline(Pipeline(f), data, params);
        Pipeline deserialized = deserialize_pipeline(data, params);

        Buffer<int> in(4, 4);
        in.fill(3);
        input.set(in);
        Buffer<int> result = deserialized.realize({4, 4});
        for (int j = 0; j < 4; j++) {
            for (int i = 0; i < 4; i++) {
                if (result(i, j) != 6) {
                    printf("Mismatch at (%d, %d): expected 6, got %d\n", i, j, result(i, j));
                    return 1;
                }
            }
        }
    }

    // storage_splits survive a round trip.
    {
        Func f("f"), g("g");
        Var xo("xo"), xi("xi");
        f(x, y) = x + y;
        g(x, y) = f(x, y);
        f.compute_root().split_storage(x, xo, xi, 4).reorder_storage(xi, y, xo);

        std::vector<uint8_t> data;
        std::map<std::string, Parameter> params;
        serialize_pipeline(Pipeline(g), data, params);
        Pipeline deserialized = deserialize_pipeline(data, params);

        bool found = false;
        std::map<std::string, Internal::Function> env =
            Internal::find_transitive_calls(deserialized.outputs()[0].function());
        for (const auto &p : env) {
            const auto &splits = p.second.schedule().storage_splits();
            if (p.second.name() == f.name() && splits.size() == 1 &&
                splits[0].old_var == x.name() && splits[0].outer == xo.name() &&
                splits[0].inner == xi.name() && is_const(splits[0].factor, 4)) {
                found = true;
            }
        }
        if (!found) {
            printf("storage_splits were not preserved by serialization\n");
            return 1;
        }

        Buffer<int> result = deserialized.realize({10, 6});
        for (int j = 0; j < 6; j++) {
            for (int i = 0; i < 10; i++) {
                if (result(i, j) != i + j) {
                    printf("Split storage mismatch at (%d, %d): got %d\n", i, j, result(i, j));
                    return 1;
                }
            }
        }
    }

    // A corrupted buffer is still rejected: raising max_depth must not
    // disable the structural verification #9395 added.
    {
        Func f("f");
        f(x, y) = x + y;

        std::vector<uint8_t> data;
        std::map<std::string, Parameter> params;
        serialize_pipeline(Pipeline(f), data, params);

        for (size_t i = data.size() / 2; i < data.size() / 2 + 32 && i < data.size(); i++) {
            data[i] ^= 0xff;
        }

        bool rejected = false;
        try {
            deserialize_pipeline(data, params);
        } catch (const Error &) {
            rejected = true;
        }
        if (!rejected) {
            printf("Deserializing a corrupted buffer should have thrown an error\n");
            return 1;
        }
    }

    printf("Success!\n");
    return 0;
}

#else

int main() {
    printf("[SKIP] Halide was compiled without serialization support.\n");
    return 0;
}

#endif
