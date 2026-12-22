import { useState } from "react";
import { Check, Copy, ShieldAlert, ShieldCheck } from "lucide-react";
import type { ReviewVerdict } from "../types";

interface GDScriptViewerProps {
  scriptPath: string;
  scriptContent: string;
  verdict: ReviewVerdict;
}

export function GDScriptViewer({ scriptPath, scriptContent, verdict }: GDScriptViewerProps) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    await navigator.clipboard.writeText(scriptContent);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  }

  const approved = verdict.status === "APPROVED";

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 px-4 py-2.5 bg-slate-950/60">
        <div className="flex items-center gap-2.5">
          <span className="text-xs font-mono text-slate-200">{scriptPath || "No script"}</span>
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium border ${
              approved
                ? "bg-emerald-500/15 text-emerald-300 border-emerald-500/30"
                : "bg-amber-500/15 text-amber-300 border-amber-500/30"
            }`}
          >
            {approved ? <ShieldCheck className="w-3 h-3" /> : <ShieldAlert className="w-3 h-3" />}
            Static Check: {verdict.status}
          </span>
        </div>

        {scriptContent && (
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-700 bg-slate-800 hover:bg-slate-700 px-2.5 py-1 text-xs text-slate-200 transition"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? "Copied" : "Copy GDScript"}
          </button>
        )}
      </div>

      {scriptContent ? (
        <pre className="p-4 text-xs font-mono leading-relaxed text-sky-100 overflow-x-auto bg-[#090d14]">
          <code>{scriptContent}</code>
        </pre>
      ) : (
        <div className="p-4 text-xs text-slate-400">
          No GDScript file generated for this query.
        </div>
      )}
    </div>
  );
}
