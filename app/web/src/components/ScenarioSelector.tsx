"use client";

import { Monitor, Database, Cpu, GitBranch, Code, Sliders } from "lucide-react";
import type { ScenarioPreset } from "@/lib/types";

const ICONS: Record<string, React.ReactNode> = {
  web_server: <Monitor className="w-5 h-5" />,
  database: <Database className="w-5 h-5" />,
  ml_training: <Cpu className="w-5 h-5" />,
  ci_cd: <GitBranch className="w-5 h-5" />,
  dev_environment: <Code className="w-5 h-5" />,
  custom: <Sliders className="w-5 h-5" />,
};

interface Props {
  scenarios: Record<string, ScenarioPreset>;
  selected: string;
  onSelect: (key: string) => void;
}

export default function ScenarioSelector({ scenarios, selected, onSelect }: Props) {
  const entries = [
    ...Object.entries(scenarios),
    [
      "custom",
      { label: "Personalizado", description: "Defina vCPU, RAM e perfil manualmente" },
    ] as const,
  ];

  return (
    <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
      {entries.map(([key, preset]) => {
        const active = selected === key;
        return (
          <button
            key={key}
            onClick={() => onSelect(key)}
            className={`
              group flex flex-col items-center gap-2 p-4 rounded-xl border-2 transition-all text-sm
              ${active
                ? "border-blue-500 bg-blue-50 text-blue-700 shadow-md ring-2 ring-blue-200"
                : "border-slate-200 bg-white hover:border-blue-300 hover:shadow-sm text-slate-600 hover:text-blue-600"
              }
            `}
          >
            <span className={`transition-transform group-hover:scale-110 ${active ? "text-blue-600" : ""}`}>
              {ICONS[key] || <Sliders className="w-5 h-5" />}
            </span>
            <span className="font-medium leading-tight text-center">{preset.label}</span>
            {"description" in preset && (
              <span className="text-xs text-slate-400 text-center leading-tight line-clamp-2">
                {preset.description}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
