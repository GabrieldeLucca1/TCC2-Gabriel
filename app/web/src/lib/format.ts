export function formatPrice(
  usd: number,
  currency: "USD" | "BRL",
  rate: number
): string {
  if (currency === "BRL") {
    const value = usd * rate;
    return value >= 1
      ? `R$ ${Math.round(value).toLocaleString("pt-BR")}`
      : `R$ ${value.toFixed(4)}`;
  }
  return usd >= 1
    ? `US$ ${Math.round(usd).toLocaleString("en-US")}`
    : `US$ ${usd.toFixed(4)}`;
}

export function starsText(stars: number): string {
  const full = Math.floor(stars);
  return "★".repeat(full) + "☆".repeat(5 - full);
}

export const PROVIDER_COLORS: Record<string, string> = {
  AWS: "#FF9900",
  Azure: "#0078D4",
  GCP: "#34A853",
};

export const PROVIDER_BG: Record<string, string> = {
  AWS: "bg-orange-500",
  Azure: "bg-blue-600",
  GCP: "bg-green-600",
};

export const PROVIDER_BORDER: Record<string, string> = {
  AWS: "border-l-orange-500",
  Azure: "border-l-blue-600",
  GCP: "border-l-green-600",
};

export const PROVIDER_TEXT: Record<string, string> = {
  AWS: "text-orange-600",
  Azure: "text-blue-600",
  GCP: "text-green-600",
};

export const PROVIDER_BG_LIGHT: Record<string, string> = {
  AWS: "bg-orange-50 border-orange-200 text-orange-700",
  Azure: "bg-blue-50 border-blue-200 text-blue-700",
  GCP: "bg-green-50 border-green-200 text-green-700",
};
