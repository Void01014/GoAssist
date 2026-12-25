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
    <div className="terminal-panel rounded-xl overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-neutral-800 px-4 py-2.5 bg-[#0a0a0a]">
        <div className="flex items-center gap-3 min-w-0">
          <div className="flex items-center gap-1.5 shrink-0">
            <span className="h-2.5 w-2.5 rounded-full bg-white" />
            <span className="h-2.5 w-2.5 rounded-full border border-neutral-600" />
            <span className="h-2.5 w-2.5 rounded-full border border-neutral-600" />
          </div>
          <span className="text-xs font-mono text-neutral-200 truncate">
            {scriptPath || "output.gd"}
          </span>
          <span
            className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 font-mono text-[10px] font-medium shrink-0 ${
              approved
                ? "bg-white text-black"
                : "border border-dashed border-neutral-500 text-neutral-200"
            }`}
          >
            {approved ? <ShieldCheck className="w-3 h-3" /> : <ShieldAlert className="w-3 h-3" />}
            {verdict.status}
          </span>
        </div>

        {scriptContent && (
          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 rounded-md border border-neutral-700 bg-[#111111] hover:bg-neutral-800 hover:border-neutral-500 px-2.5 py-1 font-mono text-[11px] text-neutral-200 transition"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-white" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? "copied" : "copy"}
          </button>
        )}
      </div>

      {scriptContent ? (
        <pre className="p-4 text-xs font-mono leading-relaxed text-neutral-100 overflow-x-auto bg-[#080808]">
          <code>{scriptContent}</code>
        </pre>
      ) : (
        <div className="p-4 font-mono text-xs text-neutral-500 bg-[#080808]">
          no script generated
        </div>
      )}
    </div>
  );
}
