import json
from pathlib import Path

data = json.loads(Path("results/phase6_statistical_results.json").read_text(encoding="utf-8"))

print("=" * 80)
print("EXPERIMENT E2: P_MAX SWEEP (10 SEEDS MEAN +- STD)")
print("=" * 80)
e2 = data["experiment_e2_pmax_sweep"]
for pmax, bdict in e2.items():
    print(f"\n--- Transmit Power Budget P_max = {pmax} W ---")
    for bname, m in bdict.items():
        ee = m["energy_efficiency"]
        rate = m["sum_rate_mbps"]
        outg = m["qos_outage_percent"]
        sic = m["sic_success_percent"]
        pwr = m["tx_power_w"]
        print(f"  {bname:35s} | EE: {ee['mean']:.4f} +- {ee['std']:.4f} Mbit/J | Rate: {rate['mean']:.3f} Mbps | Outage: {outg['mean']:.2f}% | SIC: {sic['mean']:.2f}% | Pwr: {pwr['mean']:.3f} W")

print("\n" + "=" * 80)
print("EXPERIMENT E4: DOPPLER SENSITIVITY (10 SEEDS MEAN)")
print("=" * 80)
e4 = data["experiment_e4_doppler_sensitivity"]
for fd, m in e4.items():
    d_ee = m["delayed_ee"]["mean"]
    ar_ee = m["ar1_ee"]["mean"]
    g_ee = m["gru_ee"]["mean"]
    or_ee = m["oracle_ee"]["mean"]
    gain = m["gru_ee_gain_percent"]
    print(f"  fd = {fd:3s} Hz | Delayed: {d_ee:.4f} | AR(1): {ar_ee:.4f} | GRU: {g_ee:.4f} (+{gain:.2f}%) | Oracle: {or_ee:.4f} Mbit/J")

