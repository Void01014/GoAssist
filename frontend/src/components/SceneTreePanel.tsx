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
        className="flex items-center justify-between py-1 px-2 rounded hover:bg-slate-800/70 text-xs"
        style={{ paddingLeft: `${depth * 14 + 8}px` }}
      >
        <div className="flex items-center gap-1.5 min-w-0">
          <Boxes className="w-3.5 h-3.5 text-sky-400 shrink-0" />
          <span className="font-medium text-slate-200 truncate">{node.name}</span>
          <span className="text-[10px] text-slate-500 shrink-0">({node.type})</span>
        </div>
        {node.script && (
          <span
            title={node.script}
            className="flex items-center gap-1 text-[10px] text-emerald-400 shrink-0 ml-2"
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
    <aside className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 flex flex-col h-full">
      <div className="flex items-center justify-between mb-3">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          Godot 4 SceneTree
        </h2>
        <button
          type="button"
          onClick={onRefresh}
          className="p-1 rounded hover:bg-slate-800 text-slate-400 hover:text-white transition"
          title="Refresh SceneTree"
        >
          <RefreshCw className="w-3.5 h-3.5" />
        </button>
      </div>

      <div className="mb-3 flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-2.5 py-1.5 text-xs">
        <span
          className={`h-2 w-2 rounded-full ${
            connected ? "bg-emerald-400" : "bg-amber-400"
          }`}
        />
        <span className="text-slate-200 font-medium">
          {connected ? (mode === "mock" ? "Mock Bridge" : "Connected") : "Disconnected"}
        </span>
        <span className="ml-auto text-[10px] text-slate-500">
          {status?.engine?.engine_version || "4.3"}
        </span>
      </div>

      {status?.scene_tree?.scene_path && (
        <div className="text-[11px] text-slate-400 mb-2 truncate font-mono">
          {status.scene_tree.scene_path}
        </div>
      )}

      <div className="flex-1 overflow-y-auto pr-1">
        {root ? (
          <NodeRow node={root} />
        ) : (
          <p className="text-xs text-slate-500 italic py-4 text-center">
            No active SceneTree loaded.
          </p>
        )}
      </div>
    </aside>
  );
}
