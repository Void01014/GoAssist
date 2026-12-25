import { BookOpen, ExternalLink } from "lucide-react";
import type { RAGDocument } from "../types";

export function RAGSourcesPanel({ docs }: { docs: RAGDocument[] }) {
  return (
    <div className="rounded-xl border border-neutral-800 bg-[#111111] p-4">
      <div className="flex items-center gap-2 mb-3">
        <BookOpen className="w-3.5 h-3.5 text-neutral-400" />
        <h3 className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-neutral-400">
          doc sources ({docs.length})
        </h3>
      </div>

      <div className="space-y-2">
        {docs.map((doc) => (
          <div
            key={doc.doc_id}
            className="rounded-lg border border-neutral-800 bg-[#080808] p-3 text-xs hover:border-neutral-700 transition"
          >
            <div className="flex items-center justify-between gap-2 mb-1">
              <div className="flex items-center gap-2 font-mono">
                <span className="font-semibold text-white">{doc.class_name}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded border border-neutral-800 text-neutral-400">
                  {doc.section}
                </span>
                <span className="text-[10px] text-neutral-600">v{doc.godot_version}</span>
              </div>
              {doc.source_url && (
                <a
                  href={doc.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 font-mono text-[10px] text-neutral-300 hover:text-white hover:underline"
                >
                  docs <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
            <p className="text-neutral-500 line-clamp-2">{doc.content}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
