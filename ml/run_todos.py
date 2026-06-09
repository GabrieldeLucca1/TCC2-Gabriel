"""Executa todos os experimentos ML do TCC em sequência."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SCRIPTS = [
    ROOT / "01_regressao_linear" / "run.py",
    ROOT / "02_random_forest" / "run.py",
    ROOT / "03_xgboost" / "run.py",
    ROOT / "04_kmeans" / "run.py",
    ROOT / "05_gmm" / "run.py",
    ROOT / "comparativo" / "run.py",
]


def main() -> None:
    print("=" * 60)
    print("Experimentos ML — TCC Multi-Cloud")
    print("=" * 60)
    for script in SCRIPTS:
        print(f"\n>>> {script.relative_to(ROOT)}")
        rc = subprocess.call([sys.executable, str(script)], cwd=str(ROOT))
        if rc != 0:
            sys.exit(rc)
    print("\n" + "=" * 60)
    print("Concluído. Figuras em ml/*/figuras/ e métricas em ml/*/resultados/")
    print("Próximo passo: python scripts/replicar_experimentos.py --skip-ml")
    print("=" * 60)


if __name__ == "__main__":
    main()
