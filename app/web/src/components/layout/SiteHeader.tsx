"use client";

import { Calculator, Globe } from "lucide-react";
import CurrencyToggle from "@/components/CurrencyToggle";

interface Props {
  currency: "USD" | "BRL";
  onCurrencyChange: (v: "USD" | "BRL") => void;
}

export default function SiteHeader({ currency, onCurrencyChange }: Props) {
  return (
    <header className="sticky top-0 z-50 w-full border-b border-slate-200 bg-white/80 backdrop-blur-md shadow-sm">
      <div className="max-w-5xl mx-auto flex h-16 items-center justify-between px-4 sm:px-6">
        <div className="flex items-center gap-3 min-w-0">
          <div className="rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 p-2 text-white shadow-md shadow-blue-200 shrink-0">
            <Calculator className="w-5 h-5" aria-hidden />
          </div>
          <div className="min-w-0">
            <h1 className="text-base sm:text-lg font-bold text-slate-900 leading-tight truncate">
              Cloud Calculator
            </h1>
            <p className="text-xs text-slate-500 hidden sm:block">
              Comparador de preços &middot; AWS &middot; Azure &middot; GCP
            </p>
          </div>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <div className="hidden sm:flex items-center gap-1.5 text-xs font-medium text-slate-500 mr-2">
            <Globe className="w-3.5 h-3.5" aria-hidden />
            <span>Moeda:</span>
          </div>
          <div className="flex bg-slate-100 p-1 rounded-lg border border-slate-200">
            <button
              onClick={() => onCurrencyChange("USD")}
              className={`px-3 py-1.5 text-xs font-bold rounded-md transition-all duration-200 ${
                currency === "USD"
                  ? "bg-white text-slate-900 shadow-sm ring-1 ring-slate-200"
                  : "text-slate-500 hover:text-slate-700"
              }`}
            >
              USD ($)
            </button>
            <button
              onClick={() => onCurrencyChange("BRL")}
              className={`px-3 py-1.5 text-xs font-bold rounded-md transition-all duration-200 ${
                currency === "BRL"
                  ? "bg-white text-slate-900 shadow-sm ring-1 ring-slate-200"
                  : "text-slate-500 hover:text-slate-700"
              }`}
            >
              BRL (R$)
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
