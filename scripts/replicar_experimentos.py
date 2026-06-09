"""Orquestra a replicação completa dos experimentos do TCC."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ML = REPO / "ml"


def run(label: str, script: Path, *, cwd: Path | None = None) -> None:
    print(f"\n{'=' * 60}\n>>> {label}\n{'=' * 60}")
    cmd = [sys.executable, str(script)]
    workdir = cwd or script.parent
    rc = subprocess.call(cmd, cwd=str(workdir))
    if rc != 0:
        sys.exit(rc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Replica experimentos ML + figuras do TCC")
    parser.add_argument(
        "--etl",
        action="store_true",
        help="Executa ETL antes do ML (requer .env com GCP_API_KEY para GCP)",
    )
    parser.add_argument(
        "--skip-ml",
        action="store_true",
        help="Pula ml/run_todos.py e só regenera figuras",
    )
    args = parser.parse_args()

    if args.etl:
        run("ETL multi-cloud", REPO / "etl" / "scripts" / "run_etl.py")

    if not args.skip_ml:
        run("Experimentos ML", ML / "run_todos.py", cwd=ML)

    run("Figuras EDA", ML / "escrita_tcc" / "gerar_figuras_eda.py")
    run("Sync figuras ML", ML / "escrita_tcc" / "sync_figuras_tcc.py")
    run("Diagramas cenários", REPO / "docs" / "scripts" / "gerar_diagramas_cenarios.py")
    run("Publicar docs/figuras", ML / "escrita_tcc" / "sync_docs_figuras.py")

    print(f"\n{'=' * 60}")
    print("Replicação concluída.")
    print(f"  Dataset : {REPO / 'data' / 'cloud_instances_training_data.csv'}")
    print(f"  Métricas: {ML / 'comparativo' / 'resultados'}")
    print(f"  Figuras : {REPO / 'docs' / 'figuras'}")
    print(f"  Monografia: {REPO / 'docs' / 'tcc_escrita.tex'}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
