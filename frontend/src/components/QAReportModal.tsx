import React from "react";
import { CheckCircle2, XCircle, ShieldCheck, X } from "lucide-react";

interface Props {
  report: any;
  onClose: () => void;
}

export const QAReportModal: React.FC<Props> = ({ report, onClose }) => {
  if (!report) return null;

  const checks = report.checks || {};
  const isPassed = report.overall_passed;

  return (
    <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="bg-zinc-950 border border-zinc-800 rounded-2xl max-w-xl w-full p-6 shadow-2xl overflow-hidden relative">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 text-zinc-400 hover:text-white p-1 rounded-lg"
        >
          <X className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-3 mb-4">
          <div className={`p-2.5 rounded-xl ${isPassed ? "bg-emerald-950 text-emerald-400" : "bg-rose-950 text-rose-400"}`}>
            <ShieldCheck className="w-6 h-6" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white flex items-center gap-2">
              Automated QA Audit Report
              <span className={`text-xs px-2 py-0.5 rounded-full font-semibold ${isPassed ? "bg-emerald-900/60 text-emerald-300" : "bg-rose-900/60 text-rose-300"}`}>
                {isPassed ? "PASSED (100%)" : "FAILED"}
              </span>
            </h2>
            <p className="text-xs text-zinc-400">Score: {Math.round((report.overall_score || 0) * 100)}%</p>
          </div>
        </div>

        <div className="space-y-2.5 max-h-[60vh] overflow-y-auto pr-1">
          {Object.entries(checks).map(([key, val]: [string, any]) => {
            const passed = val?.passed ?? true;
            return (
              <div
                key={key}
                className={`p-3 rounded-xl border text-xs flex items-start gap-3 ${
                  passed ? "bg-zinc-900/60 border-zinc-800/80" : "bg-rose-950/40 border-rose-900/50"
                }`}
              >
                {passed ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                ) : (
                  <XCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                )}
                <div className="flex-1">
                  <div className="font-semibold text-zinc-200 capitalize">
                    {key.replace(/_/g, " ")}
                  </div>
                  {val?.violations && val.violations.length > 0 && (
                    <ul className="mt-1 list-disc list-inside text-rose-300 text-[11px] space-y-0.5">
                      {val.violations.map((v: string, i: number) => (
                        <li key={i}>{v}</li>
                      ))}
                    </ul>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        <div className="mt-6 flex justify-end">
          <button
            onClick={onClose}
            className="px-4 py-2 bg-zinc-800 hover:bg-zinc-700 text-white text-xs font-medium rounded-xl transition"
          >
            Close Report
          </button>
        </div>
      </div>
    </div>
  );
};
