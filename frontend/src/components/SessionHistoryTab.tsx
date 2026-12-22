import { History } from "lucide-react";
import type { SessionTurn } from "../types";

export function SessionHistoryTab({ turns }: { turns: SessionTurn[] }) {
  const approvedCount = turns.filter((t) => t.review_status === "APPROVED").length;
  const approvalRate = turns.length > 0 ? Math.round((approvedCount / turns.length) * 100) : 0;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Session Turns</div>
          <div className="text-2xl font-semibold text-white mt-1">{turns.length}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Approved Runs</div>
          <div className="text-2xl font-semibold text-emerald-400 mt-1">{approvedCount}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
          <div className="text-xs text-slate-400">Approval Rate</div>
          <div className="text-2xl font-semibold text-sky-400 mt-1">{approvalRate}%</div>
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="flex items-center gap-2 mb-3">
          <History className="w-4 h-4 text-sky-400" />
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
            Session Turn History
          </h3>
        </div>
        {turns.length === 0 ? (
          <p className="text-xs text-slate-500 py-6 text-center">
            No turns recorded in this session yet. Submit a Godot 4 prompt in the Workbench tab.
          </p>
        ) : (
          <div className="space-y-2.5">
            {turns.map((turn, idx) => (
              <div
                key={`${turn.timestamp}-${idx}`}
                className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="font-mono text-sky-300">{turn.intent}</span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[10px] font-medium ${
                      turn.review_status === "APPROVED"
                        ? "bg-emerald-500/15 text-emerald-300"
                        : "bg-amber-500/15 text-amber-300"
                    }`}
                  >
                    {turn.review_status}
                  </span>
                </div>
                <p className="text-slate-200 font-medium">{turn.prompt}</p>
                {turn.script_path && (
                  <p className="text-slate-400 font-mono mt-1">Script: {turn.script_path}</p>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
