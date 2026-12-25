import { History } from "lucide-react";
import type { SessionTurn } from "../types";

export function SessionHistoryTab({ turns }: { turns: SessionTurn[] }) {
  const approvedCount = turns.filter((t) => t.review_status === "APPROVED").length;
  const approvalRate = turns.length > 0 ? Math.round((approvedCount / turns.length) * 100) : 0;

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-3 gap-3">
        <div className="terminal-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-neutral-500">
            turns
          </div>
          <div className="font-mono text-2xl font-semibold text-white mt-1">{turns.length}</div>
        </div>
        <div className="terminal-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-neutral-500">
            approved
          </div>
          <div className="font-mono text-2xl font-semibold text-white mt-1">{approvedCount}</div>
        </div>
        <div className="terminal-panel rounded-xl p-4">
          <div className="font-mono text-[10px] uppercase tracking-[0.14em] text-neutral-500">
            pass rate
          </div>
          <div className="font-mono text-2xl font-semibold text-white mt-1">{approvalRate}%</div>
        </div>
      </div>

      <div className="terminal-panel rounded-xl p-4">
        <div className="flex items-center gap-2 mb-3">
          <History className="w-3.5 h-3.5 text-neutral-400" />
          <h3 className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-neutral-400">
            session history
          </h3>
        </div>
        {turns.length === 0 ? (
          <p className="font-mono text-xs text-neutral-600 py-8 text-center">
            no commands recorded yet
          </p>
        ) : (
          <div className="space-y-2.5">
            {turns.map((turn, idx) => {
              const approved = turn.review_status === "APPROVED";
              return (
                <div
                  key={`${turn.timestamp}-${idx}`}
                  className="rounded-lg border border-neutral-800 bg-[#080808] p-3 text-xs hover:border-neutral-700 transition"
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-mono text-neutral-300">{turn.intent}</span>
                    <span
                      className={`px-2 py-0.5 rounded-full font-mono text-[10px] font-medium ${
                        approved
                          ? "bg-white text-black"
                          : "border border-dashed border-neutral-500 text-neutral-300"
                      }`}
                    >
                      {turn.review_status}
                    </span>
                  </div>
                  <p className="text-neutral-100">{turn.prompt}</p>
                  {turn.script_path && (
                    <p className="text-neutral-500 font-mono text-[11px] mt-1">
                      {turn.script_path}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
