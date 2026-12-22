import { BookOpen, ExternalLink } from "lucide-react";
import type { RAGDocument } from "../types";

export function RAGSourcesPanel({ docs }: { docs: RAGDocument[] }) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="flex items-center gap-2 mb-3">
        <BookOpen className="w-4 h-4 text-emerald-400" />
        <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Godot 4 RAG Sources ({docs.length})
        </h3>
      </div>

      <div className="space-y-2.5">
        {docs.map((doc) => (
          <div
            key={doc.doc_id}
            className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
          >
            <div className="flex items-center justify-between gap-2 mb-1">
              <div className="flex items-center gap-2">
                <span className="font-semibold text-sky-300">{doc.class_name}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-slate-400">
                  {doc.section}
                </span>
                <span className="text-[10px] text-slate-500">v{doc.godot_version}</span>
              </div>
              {doc.source_url && (
                <a
                  href={doc.source_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 text-[11px] text-sky-400 hover:underline"
                >
                  Docs <ExternalLink className="w-3 h-3" />
                </a>
              )}
            </div>
            <p className="text-slate-400 line-clamp-2">{doc.content}</p>
          </div>
        ))}
      </div>
    </div>
  );
}
