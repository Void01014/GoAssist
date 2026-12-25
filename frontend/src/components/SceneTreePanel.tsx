import { Boxes, FileCode2, RefreshCw } from "lucide-react";
import type { GodotStatusResponse, SceneNodeInfo } from "../types";

interface SceneTreePanelProps {
  status: GodotStatusResponse | null;
  onRefresh: () => void;
}

function NodeRow({ node, depth = 0 }: { node: SceneNodeInfo; depth?: number }) {
  return (
    <div>
      <div
        className="flex items-center justify-between py-1.5 px-2 rounded-md hover:bg-white/[0.05] text-xs font-mono transition"
        style={{ paddingLeft: `${depth * 14 + 8}px` }}
      >
        <div className="flex items-center gap-1.5 min-w-0">
          {depth > 0 && <span className="text-neutral-700 shrink-0">└</span>}
          <Boxes className="w-3.5 h-3.5 text-neutral-300 shrink-0" />
          <span className="text-neutral-100 truncate">{node.name}</span>
          <span className="text-[10px] text-neutral-500 shrink-0">({node.type})</span>
        </div>
        {node.script && (
          <span
            title={node.script}
            className="flex items-center gap-1 text-[10px] text-white shrink-0 ml-2"
          >
            <FileCode2 className="w-3 h-3" />
          </span>
        )}
      </div>
      {node.children?.map((child) => (
        <NodeRow key={`${node.path}/${child.name}`} node={child} depth={depth + 1} />
      ))}
    </div>
  );
}

export function SceneTreePanel({ status, onRefresh }: SceneTreePanelProps) {
  const connected = Boolean(status?.connected);
  const mode = status?.engine?.mode || "mock";
  const root = status?.scene_tree?.root || null;

  return (
    <aside className="terminal-panel rounded-xl p-4 flex flex-col h-full">
      <div className="flex items-center justify-between mb-3">
        <h2 className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-neutral-400">
          Scene Tree
        </h2>
        <button
          type="button"
          onClick={onRefresh}
          className="p-1.5 rounded-md border border-transparent hover:border-neutral-700 hover:bg-white/[0.04] text-neutral-400 hover:text-white transition"
          title="Refresh Scene Tree"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>

      <div className="mb-3 flex items-center gap-2 rounded-lg border border-neutral-800 bg-[#080808] px-2.5 py-1.5 font-mono text-[11px]">
        <span
          className={`h-2 w-2 rounded-full ${
            connected && mode !== "mock"
              ? "bg-white shadow-[0_0_8px_rgba(255,255,255,0.8)] animate-pulse"
              : connected
              ? "bg-neutral-400"
              : "bg-neutral-700 border border-neutral-500"
          }`}
        />
        <span className="text-neutral-200">
          {connected ? (mode === "mock" ? "mock" : "live") : "offline"}
        </span>
        <span className="ml-auto text-[10px] text-neutral-500">
          v{status?.engine?.engine_version || "4.3"}
        </span>
      </div>

      {status?.scene_tree?.scene_path && (
        <div className="font-mono text-[11px] text-neutral-500 mb-2 truncate px-1">
          {status.scene_tree.scene_path}
        </div>
      )}

      <div className="flex-1 overflow-y-auto pr-1">
        {root ? (
          <NodeRow node={root} />
        ) : (
          <p className="font-mono text-xs text-neutral-600 py-6 text-center">
            no active scene
          </p>
        )}
      </div>
    </aside>
  );
}
