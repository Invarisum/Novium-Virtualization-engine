from novium_virt import NveWorkload, Phase, plan

wl = NveWorkload("llm-7b", phases=[
    Phase("prefill", flops=2.5e12, bytes=512 << 20, affinity="max_flops"),
    Phase("decode", flops=5.0e10, bytes=64 << 20, affinity="min_latency"),
])

for s in plan(wl):
    print(f"phase {s['phase']:8} -> {s['device']:12} expect {s['expect_ms']} ms migrate {s['migrate_mib']} MiB")
print("No rewrite needed: app submitted prefill+decode, engine routed GPU vs NPU.")
