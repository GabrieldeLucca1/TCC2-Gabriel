"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  LayoutDashboard,
  Server,
  Layers,
  TrendingDown,
  Search,
  Trophy,
  Scale,
} from "lucide-react";

const NAV_ITEMS = [
  { href: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { href: "/catalogo", label: "Catálogo", icon: Server },
  { href: "/clusters", label: "Clusters", icon: Layers },
  { href: "/predicao", label: "Predição", icon: TrendingDown },
  { href: "/recomendacoes", label: "Recomendações", icon: Search },
  { href: "/ranking", label: "Ranking", icon: Trophy },
  { href: "/comparar", label: "Comparar", icon: Scale },
];

interface NavProps {
  currency: "USD" | "BRL";
  onCurrencyChange: (v: "USD" | "BRL") => void;
}

export default function Navigation({ currency, onCurrencyChange }: NavProps) {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-50 w-full border-b border-slate-200 bg-white/80 backdrop-blur-md shadow-sm">
      <div className="max-w-7xl mx-auto flex h-16 items-center justify-between px-4 sm:px-6">
        <div className="flex items-center gap-6">
          <Link href="/" className="flex items-center gap-3 min-w-0">
            <div className="rounded-xl bg-gradient-to-br from-blue-600 to-indigo-600 p-2 text-white shadow-md shadow-blue-200 shrink-0">
              <Server className="w-5 h-5" aria-hidden />
            </div>
            <div className="min-w-0">
              <h1 className="text-base sm:text-lg font-bold text-slate-900 leading-tight truncate">
                Cloud Calculator
              </h1>
              <p className="text-xs text-slate-500 hidden md:block">
                Comparador de preços · AWS · Azure · GCP
              </p>
            </div>
          </Link>

          <nav className="hidden lg:flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`flex items-center gap-2 px-3 py-2 rounded-lg text-sm font-medium transition-all ${
                    isActive
                      ? "bg-blue-50 text-blue-700 ring-1 ring-blue-200"
                      : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
                  }`}
                >
                  <Icon className="w-4 h-4" aria-hidden />
                  <span>{item.label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-3 shrink-0">
          <div className="hidden sm:flex items-center gap-1.5 text-xs font-medium text-slate-500 mr-2">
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

      <nav className="lg:hidden flex items-center gap-1 px-4 pb-2 overflow-x-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = pathname === item.href;
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
                isActive
                  ? "bg-blue-50 text-blue-700 ring-1 ring-blue-200"
                  : "text-slate-600 hover:bg-slate-100"
              }`}
            >
              <Icon className="w-3.5 h-3.5" aria-hidden />
              <span>{item.label}</span>
            </Link>
          );
        })}
      </nav>
    </header>
  );
}
