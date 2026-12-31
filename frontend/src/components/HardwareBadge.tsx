import React from "react";
import { HardwareInfo } from "../api";
import { Cpu, HardDrive, Zap, AlertTriangle } from "lucide-react";

interface Props {
  hw: HardwareInfo | null;
}

export const HardwareBadge: React.FC<Props> = ({ hw }) => {
  if (!hw) return null;

  const isCpuOnly = !hw.hardware.has_cuda;

  return (
    <div className="flex items-center gap-3 bg-zinc-900 border border-zinc-800 rounded-xl px-4 py-2.5 text-xs text-zinc-300 shadow-sm">
      <div className="flex items-center gap-1.5 font-medium text-zinc-200">
        <Cpu className="w-3.5 h-3.5 text-indigo-400" />
        <span>{hw.hardware.device_name}</span>
      </div>

      <div className="h-3.5 w-px bg-zinc-800" />

      <div className="flex items-center gap-1.5 text-zinc-400">
        <HardDrive className="w-3.5 h-3.5" />
        <span>RAM: {hw.hardware.ram_gb} GB</span>
      </div>

      <div className="h-3.5 w-px bg-zinc-800" />

      <div className="flex items-center gap-1.5 font-medium">
        <Zap className="w-3.5 h-3.5 text-amber-400" />
        <span className={isCpuOnly ? "text-amber-400" : "text-emerald-400"}>
          {isCpuOnly ? "Ken Burns 4K (CPU)" : hw.active_motion_provider}
        </span>
      </div>

      {isCpuOnly && !hw.colab_bridge_configured && (
        <span className="hidden md:inline-flex items-center gap-1 text-[11px] bg-amber-950/60 border border-amber-800/60 text-amber-300 px-2 py-0.5 rounded-full">
          <AlertTriangle className="w-3 h-3" />
          I2V GPU Bridge not connected
        </span>
      )}
    </div>
  );
};
