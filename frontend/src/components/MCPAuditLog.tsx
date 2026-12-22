import { Terminal, Check, X } from "lucide-react";
import type { ToolCallRecord } from "../types";

export function MCPAuditLog({ calls }: { calls: ToolCallRecord[] }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex items-center gap-2 mb-3">
        <Terminal className="w-4 h-4 text-sky-400" />
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          MCP Tool Audit Log ({calls.length})
        </h3>
      </div>
      <div className="space-y-1.5 max-h-56 overflow-y-auto pr-1">
        {calls.map((call, idx) => (
          <div
            key={`${call.tool_name}-${idx}`}
            className="flex items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-slate-950/70 px-3 py-1.5 text-xs"
          >
            <div className="flex items-center gap-2 min-w-0">
              {call.success ? (
                <Check className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              ) : (
                <X className="w-3.5 h-3.5 text-rose-400 shrink-0" />
              )}
              <span className="font-mono text-sky-300 shrink-0">{call.tool_name}</span>
              <span className="text-slate-400 truncate">{call.summary || call.error}</span>
            </div>
            <span className="text-[11px] font-mono text-slate-500 shrink-0">
              {call.duration_ms.toFixed(1)}ms
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}
