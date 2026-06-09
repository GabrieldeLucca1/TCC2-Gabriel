"""
Motor de Similaridade — KNN para encontrar instâncias equivalentes
"""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer


class SimilarityEngine:
    """
    Motor de similaridade baseado em KNN com distância Euclidiana.

    Objetivo: Encontrar instâncias tecnicamente equivalentes
    para uma dada instância de referência, ordenadas por similaridade.
    """

    FEATURES_NUMERIC = ["vcpus", "ram_gb", "gpu_count", "ram_per_vcpu"]
    FEATURES_CATEGORICAL = ["category"]
    FEATURES_ALL = FEATURES_NUMERIC + FEATURES_CATEGORICAL

    def __init__(self):
        self.scaler = None
        self.encoder = None
        self.preprocessor = None
        self.knn = None
        self.df_instances = None
        self.fitted = False

    def fit(self, df: pd.DataFrame):
        """
        Treina o motor de similaridade com o dataset de instâncias.

        Args:
            df: DataFrame com colunas de instâncias (deve conter features + id, provider, etc.)
        """
        self.df_instances = df.copy()

        df["ram_per_vcpu"] = df["ram_gb"] / df["vcpus"]
        df["category"] = df["category"].fillna("general_purpose")

        X = df[self.FEATURES_ALL].copy()

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), self.FEATURES_NUMERIC),
                ("cat", OneHotEncoder(sparse_output=False, handle_unknown="ignore"), self.FEATURES_CATEGORICAL),
            ]
        )

        X_processed = self.preprocessor.fit_transform(X)

        self.knn = NearestNeighbors(
            n_neighbors=6,
            metric="euclidean",
            algorithm="ball_tree",
            n_jobs=-1,
        )
        self.knn.fit(X_processed)

        self.fitted = True

        return self

    def find_similar(
        self,
        vcpus: int,
        ram_gb: float,
        gpu_count: int = 0,
        category: str = "general_purpose",
        provider: str = None,
        top_n: int = 5,
        exclude_instance_ids: list = None,
    ) -> list[dict]:
        """
        Encontra as N instâncias mais similares às especificações fornecidas.

        Args:
            vcpus: Número de vCPUs
            ram_gb: Quantidade de RAM em GB
            gpu_count: Número de GPUs
            category: Categoria da instância
            provider: Provedor preferido (opcional)
            top_n: Número de alternativas a retornar
            exclude_instance_ids: IDs de instâncias a excluir

        Returns:
            Lista de dicionários com instâncias similares e metadados
        """
        if not self.fitted:
            raise ValueError("Motor não foi treinado. Chame fit() primeiro.")

        ram_per_vcpu = ram_gb / vcpus if vcpus > 0 else 0

        X_query = pd.DataFrame(
            [[vcpus, ram_gb, gpu_count, ram_per_vcpu, category]],
            columns=self.FEATURES_ALL,
        )

        X_processed = self.preprocessor.transform(X_query)

        distances, indices = self.knn.kneighbors(X_processed, n_neighbors=top_n + 1)

        results = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            instance = self.df_instances.iloc[idx]

            if exclude_instance_ids and instance["id"] in exclude_instance_ids:
                continue

            if provider and instance["provider"] != provider:
                if len([r for r in results if r["provider"] == provider]) >= top_n:
                    continue

            similarity_score = 1 / (1 + dist)

            results.append(
                {
                    "rank": len(results) + 1,
                    "id": int(instance["id"]),
                    "provider": instance["provider"],
                    "instance_type": instance["instance_type"],
                    "vcpus": int(instance["vcpus"]),
                    "ram_gb": float(instance["ram_gb"]),
                    "gpu_count": int(instance["gpu_count"]),
                    "price_per_hour_usd": float(instance["price_per_hour_usd"]),
                    "price_per_month_usd": float(instance["price_per_month_usd"]),
                    "similarity_score": round(float(similarity_score), 4),
                    "distance": round(float(dist), 4),
                    "cluster_id": int(instance.get("cluster_id", 0)) if pd.notna(instance.get("cluster_id")) else None,
                    "cluster_name": instance.get("cluster_name", None),
                }
            )

            if len(results) >= top_n:
                break

        return results

    def find_similar_by_id(
        self,
        instance_id: int,
        top_n: int = 5,
        exclude_self: bool = True,
    ) -> tuple[dict, list[dict]]:
        """
        Encontra instâncias similares a uma instância do catálogo pelo ID.

        Args:
            instance_id: ID da instância de referência
            top_n: Número de alternativas a retornar
            exclude_self: Se True, exclui a própria instância

        Returns:
            Tupla (instância_original, lista_de_similares)
        """
        if not self.fitted:
            raise ValueError("Motor não foi treinado. Chame fit() primeiro.")

        try:
            original_idx = self.df_instances[self.df_instances["id"] == instance_id].index[0]
        except IndexError:
            raise ValueError(f"Instância com ID {instance_id} não encontrada.")

        original = self.df_instances.iloc[original_idx]

        X_processed = self.preprocessor.transform(
            self.df_instances.iloc[[original_idx]][self.FEATURES_ALL]
        )

        max_neighbors = top_n + 1 if exclude_self else top_n
        distances, indices = self.knn.kneighbors(X_processed, n_neighbors=max_neighbors)

        exclude_ids = [instance_id] if exclude_self else []
        results = []

        for dist, idx in zip(distances[0], indices[0]):
            instance = self.df_instances.iloc[idx]

            if instance["id"] in exclude_ids:
                continue

            similarity_score = 1 / (1 + dist)

            results.append(
                {
                    "rank": len(results) + 1,
                    "id": int(instance["id"]),
                    "provider": instance["provider"],
                    "instance_type": instance["instance_type"],
                    "vcpus": int(instance["vcpus"]),
                    "ram_gb": float(instance["ram_gb"]),
                    "gpu_count": int(instance["gpu_count"]),
                    "price_per_hour_usd": float(instance["price_per_hour_usd"]),
                    "price_per_month_usd": float(instance["price_per_month_usd"]),
                    "similarity_score": round(float(similarity_score), 4),
                    "distance": round(float(dist), 4),
                    "cluster_id": int(instance.get("cluster_id", 0)) if pd.notna(instance.get("cluster_id")) else None,
                    "cluster_name": instance.get("cluster_name", None),
                }
            )

            if len(results) >= top_n:
                break

        original_dict = {
            "id": int(original["id"]),
            "provider": original["provider"],
            "instance_type": original["instance_type"],
            "vcpus": int(original["vcpus"]),
            "ram_gb": float(original["ram_gb"]),
            "gpu_count": int(original["gpu_count"]),
            "price_per_hour_usd": float(original["price_per_hour_usd"]),
            "price_per_month_usd": float(original["price_per_month_usd"]),
            "cluster_id": int(original.get("cluster_id", 0)) if pd.notna(original.get("cluster_id")) else None,
            "cluster_name": original.get("cluster_name", None),
            "value_score": float(original.get("value_score", 1.0)) if pd.notna(original.get("value_score")) else 1.0,
        }

        return original_dict, results

    def get_total_candidates(self) -> int:
        """Retorna o número total de instâncias no dataset."""
        return len(self.df_instances) if self.fitted else 0


similarity_engine = SimilarityEngine()
