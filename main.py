"""
AI Respiratory Diagnostics System — entry point.

DISCLAIMER
----------
This software is for EDUCATIONAL AND RESEARCH PURPOSES ONLY.
It is NOT a medical device and MUST NOT be used to diagnose or treat
any patient. Always consult a qualified healthcare professional.

Usage
-----
  python main.py demo              # run full demo across all conditions
  python main.py demo pneumonia    # demo one specific condition
  python main.py plot              # show waveform / motion plots (requires matplotlib)
  python main.py accuracy          # print cross-validation accuracy report
"""

import sys
import time
import os

# Ensure script runs from its own directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Force UTF-8 output on Windows so box-drawing chars don't crash
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from conditions import CONDITIONS, CONDITION_KEYS, SEVERITY_LABELS
from audio_analyzer import AudioAnalyzer
from touch_analyzer import TouchAnalyzer
from video_analyzer import VideoAnalyzer
from fusion_engine import FusionEngine


# ── Console formatting helpers ────────────────────────────────────────────────

WIDTH = 72

_SEVERITY_COLOUR = {
    0: "\033[92m",   # green  — None
    1: "\033[96m",   # cyan   — Mild
    2: "\033[93m",   # yellow — Moderate
    3: "\033[91m",   # red    — Severe
    4: "\033[95m",   # magenta — Critical
}
_RESET = "\033[0m"
_BOLD  = "\033[1m"


def _colour(text, code):
    """Wrap text in ANSI colour if stdout supports it."""
    if hasattr(sys.stdout, "isatty") and sys.stdout.isatty():
        return f"{code}{text}{_RESET}"
    return text


def _banner(title: str):
    pad = (WIDTH - len(title) - 2) // 2
    print("\n" + "=" * WIDTH)
    print(" " * pad + f" {_BOLD}{title}{_RESET} ")
    print("=" * WIDTH)


def _section(title: str):
    print(f"\n{'-' * WIDTH}")
    print(f"  {_BOLD}{title}{_RESET}")
    print("-" * WIDTH)


def _row(label: str, value: str, indent: int = 4):
    print(f"{'':>{indent}}{label:<26}{value}")


# ── Diagnostic display ────────────────────────────────────────────────────────

def _print_report(report: dict):
    sev = report["severity"]
    sev_colour = _SEVERITY_COLOUR.get(sev, "")

    _section("DIAGNOSIS")
    print(f"    {_BOLD}Primary:{_RESET} "
          f"{_colour(report['primary_condition'], _BOLD)} "
          f"(confidence: {report['primary_confidence']:.0%})")
    print(f"    Severity:  "
          f"{_colour(report['severity_label'], sev_colour)}")
    print(f"    {report['description']}")

    if report["differential"]:
        print(f"\n    Differential diagnoses:")
        for d in report["differential"]:
            print(f"      • {d['condition']:<30} {d['confidence']:.0%}")

    _section("AUDIO FINDINGS  (auscultation)")
    af = report["audio_findings"]
    _row("Breath sounds:", af["breath_sounds"])
    _row("Adventitious:", ", ".join(af["adventitious"]))
    _row("Intensity:", af["intensity"])
    _row("Wheeze score:", f"{af['wheeze_score']:.1f}  (>4.5 = wheeze)")
    _row("Crackle score:", f"{af['crackle_score']:.1f}  (>6.0 = crackles)")
    _row("I:E ratio:", f"{af['ie_ratio']:.2f}  (<0.45 = prolonged expiration)")

    _section("TOUCH FINDINGS  (percussion & palpation)")
    tf = report["touch_findings"]
    _row("Percussion left:", tf["percussion_left"])
    _row("Percussion right:", tf["percussion_right"])
    _row("Fremitus left:", tf["fremitus_left"])
    _row("Fremitus right:", tf["fremitus_right"])
    _row("Chest expansion:", tf["expansion"])
    _row("Tracheal position:", tf["trachea"])
    _row("Chest rigidity:", f"{tf['chest_rigidity']:.1f} / 3")

    _section("VISUAL FINDINGS  (video analysis)")
    vf = report["video_findings"]
    _row("Respiratory rate:", vf["respiratory_rate"])
    _row("I:E ratio:", vf["ie_ratio"])
    _row("Regularity:", vf["regularity"])
    _row("Chest symmetry:", vf["chest_symmetry"])
    _row("Accessory muscles:", vf["accessory_muscles"])
    _row("Cyanosis:", vf["cyanosis"])
    _row("Breathing effort:", vf["breathing_effort"])
    _row("Pattern:", vf["breathing_pattern"])

    _section("RECOMMENDATIONS")
    for r in report["recommendations"]:
        print(f"    • {r}")

    _section("PROBABILITY BREAKDOWN")
    for cond, prob in report["probabilities"].items():
        bar_len = int(prob * 40)
        bar = "#" * bar_len + "-" * (40 - bar_len)
        name = CONDITIONS[cond]["name"]
        print(f"    {name:<26} {bar}  {prob:.1%}")

    print("\n" + "═" * WIDTH)


# ── Demo runner ───────────────────────────────────────────────────────────────

def run_demo(engine: FusionEngine, target_conditions=None):
    audio = AudioAnalyzer()
    touch = TouchAnalyzer()
    video = VideoAnalyzer()

    conditions = target_conditions or CONDITION_KEYS

    for cond in conditions:
        name = CONDITIONS[cond]["name"]
        _banner(f"SIMULATED PATIENT — {name.upper()}")

        # Gather sensor readings
        a_feat, a_find = audio.analyze(condition_hint=cond)
        t_feat, t_find = touch.analyze(condition_hint=cond)
        v_feat, v_find = video.analyze(condition_hint=cond)

        # Fuse and report
        report = engine.diagnose(a_feat, t_feat, v_feat, a_find, t_find, v_find)
        _print_report(report)

        if len(conditions) > 1:
            input("\n  Press ENTER for the next patient ...")


# ── Accuracy evaluation ───────────────────────────────────────────────────────

def run_accuracy(engine: FusionEngine):
    import audio_analyzer as _a
    import touch_analyzer as _t
    import video_analyzer as _v
    import numpy as np
    from sklearn.metrics import classification_report

    print("\nGenerating evaluation set (100 samples / condition) …")
    rng = np.random.default_rng(999)
    X, y_true = [], []
    for cond in CONDITION_KEYS:
        for _ in range(100):
            af = _a.simulate_features(cond, rng)
            tf = _t.simulate_features(cond, rng)
            vf = _v.simulate_features(cond, rng)
            X.append(np.concatenate([af, tf, vf]))
            y_true.append(cond)

    X = np.array(X, dtype=np.float32)
    y_pred = engine.pipeline.predict(X)

    target_names = [CONDITIONS[c]["name"] for c in engine.pipeline.classes_]
    label_map = {c: CONDITIONS[c]["name"] for c in engine.pipeline.classes_}
    y_true_named = [label_map[c] for c in y_true]
    y_pred_named = [label_map[c] for c in y_pred]

    print("\n" + classification_report(y_true_named, y_pred_named,
                                       target_names=target_names))


# ── Plot helpers ──────────────────────────────────────────────────────────────

def run_plots(engine: FusionEngine):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Run: pip install matplotlib")
        return

    audio = AudioAnalyzer()
    video = VideoAnalyzer()

    fig, axes = plt.subplots(3, 3, figsize=(16, 10))
    fig.suptitle("Respiratory Waveforms by Condition", fontsize=14, fontweight="bold")

    conditions_to_plot = CONDITION_KEYS[:9]
    for ax, cond in zip(axes.flat, conditions_to_plot):
        sr, wave = audio.generate_waveform(cond)
        t = [i / sr for i in range(min(len(wave), sr * 3))]
        ax.plot(t, wave[:len(t)], linewidth=0.6, color="#2196F3")
        ax.set_title(CONDITIONS[cond]["name"], fontsize=9, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel("Amplitude", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("waveforms.png", dpi=120)
    print("Saved waveforms.png")

    # Chest motion plot
    fig2, axes2 = plt.subplots(2, 4, figsize=(16, 6))
    fig2.suptitle("Chest-Wall Motion Signals by Condition", fontsize=14, fontweight="bold")
    for ax, cond in zip(axes2.flat, CONDITION_KEYS):
        motion = video.generate_motion(cond)
        t = [i / 30 for i in range(len(motion))]
        ax.plot(t, motion, linewidth=0.8, color="#4CAF50")
        ax.set_title(CONDITIONS[cond]["name"], fontsize=9, fontweight="bold")
        ax.set_xlabel("Time (s)", fontsize=7)
        ax.set_ylabel("Displacement (px)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("chest_motion.png", dpi=120)
    print("Saved chest_motion.png")
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * WIDTH)
    print(f"{'AI RESPIRATORY DIAGNOSTICS SYSTEM':^{WIDTH}}")
    print(f"{'Educational / Research Use Only':^{WIDTH}}")
    print("=" * WIDTH)
    print("\n  [!] DISCLAIMER: NOT FOR CLINICAL USE. Educational purposes only.")
    print("      Always consult a licensed medical professional.\n")

    # Parse args
    args = sys.argv[1:]
    mode = args[0].lower() if args else "demo"

    # One-time model training
    print("Initialising AI engine ...")
    t0 = time.perf_counter()
    engine = FusionEngine()
    engine.train(verbose=True)
    print(f"  Training complete in {time.perf_counter() - t0:.1f}s.\n")

    if mode == "demo":
        # Optional: single condition
        if len(args) > 1:
            cond = args[1].lower().replace(" ", "_").replace("-", "_")
            # Fuzzy match
            matches = [k for k in CONDITION_KEYS if cond in k]
            if not matches:
                print(f"Unknown condition '{cond}'. Available: {', '.join(CONDITION_KEYS)}")
                sys.exit(1)
            run_demo(engine, matches)
        else:
            run_demo(engine)

    elif mode == "accuracy":
        run_accuracy(engine)

    elif mode == "plot":
        run_plots(engine)

    else:
        print(f"Unknown mode '{mode}'. Valid modes: demo, accuracy, plot")
        sys.exit(1)


if __name__ == "__main__":
    main()
