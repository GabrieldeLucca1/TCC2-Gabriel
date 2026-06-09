"use client";

interface Props {
  currency: "USD" | "BRL";
  setCurrency: (c: "USD" | "BRL") => void;
}

export default function CurrencyToggle({ currency, setCurrency }: Props) {
  return (
    <div
      className="inline-flex rounded-lg border border-slate-200 overflow-hidden shadow-sm"
      role="group"
      aria-label="Moeda de exibição"
    >
      {(["USD", "BRL"] as const).map((c) => (
        <button
          key={c}
          type="button"
          onClick={() => setCurrency(c)}
          className={`px-3 py-1.5 text-xs font-semibold transition-all ${
            currency === c
              ? "bg-blue-600 text-white shadow-inner"
              : "bg-white text-slate-500 hover:bg-slate-50 hover:text-slate-700"
          }`}
        >
          {c === "USD" ? "USD $" : "BRL R$"}
        </button>
      ))}
    </div>
  );
}
