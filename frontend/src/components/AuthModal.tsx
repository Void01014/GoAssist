import { useState } from "react";
import { Terminal } from "lucide-react";
import { loginUser, registerUser } from "../api/client";
import type { TokenResponse } from "../types";

interface AuthModalProps {
  onAuthenticated: (data: TokenResponse) => void;
}

export function AuthModal({ onAuthenticated }: AuthModalProps) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("demo@goassist.dev");
  const [password, setPassword] = useState("GoAssist2025!");
  const [fullName, setFullName] = useState("Godot Architect");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const resp =
        mode === "login"
          ? await loginUser(email, password)
          : await registerUser(email, password, fullName);
      onAuthenticated(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen flex items-center justify-center bg-terminal-grid px-4">
      <div className="w-full max-w-md terminal-panel rounded-2xl overflow-hidden shadow-[0_24px_80px_rgba(0,0,0,0.85)]">
        <div className="flex items-center justify-between px-4 py-2.5 border-b border-neutral-800 bg-[#0a0a0a]">
          <div className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-full bg-white" />
            <span className="h-2.5 w-2.5 rounded-full border border-neutral-600" />
            <span className="h-2.5 w-2.5 rounded-full border border-neutral-600" />
          </div>
          <span className="font-mono text-[11px] text-neutral-500">goassist://auth</span>
          <span className="w-10" />
        </div>

        <div className="p-7">
          <div className="flex items-center gap-3 mb-6">
            <div className="h-9 w-9 rounded-lg bg-white text-black flex items-center justify-center">
              <Terminal className="w-4 h-4 stroke-[2.2]" />
            </div>
            <div>
              <h1 className="font-mono text-base font-semibold text-white tracking-tight">
                GoAssist
              </h1>
              <p className="font-mono text-[11px] text-neutral-500">
                authenticate session
              </p>
            </div>
          </div>

          <div className="grid grid-cols-2 gap-1 rounded-lg bg-[#080808] border border-neutral-800 p-1 mb-5 font-mono text-xs">
            <button
              type="button"
              onClick={() => setMode("login")}
              className={`py-1.5 rounded-md transition-all ${
                mode === "login"
                  ? "bg-white text-black font-medium"
                  : "text-neutral-400 hover:text-white"
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => setMode("register")}
              className={`py-1.5 rounded-md transition-all ${
                mode === "register"
                  ? "bg-white text-black font-medium"
                  : "text-neutral-400 hover:text-white"
              }`}
            >
              Register
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === "register" && (
              <div>
                <label className="block font-mono text-[11px] uppercase tracking-wider text-neutral-400 mb-1.5">
                  Full Name
                </label>
                <input
                  type="text"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  className="w-full rounded-lg border border-neutral-800 bg-[#080808] px-3 py-2 font-mono text-sm text-white focus:border-white/50 focus:outline-none focus:ring-1 focus:ring-white/20 transition"
                  required
                />
              </div>
            )}
            <div>
              <label className="block font-mono text-[11px] uppercase tracking-wider text-neutral-400 mb-1.5">
                Email
              </label>
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="w-full rounded-lg border border-neutral-800 bg-[#080808] px-3 py-2 font-mono text-sm text-white focus:border-white/50 focus:outline-none focus:ring-1 focus:ring-white/20 transition"
                required
              />
            </div>
            <div>
              <label className="block font-mono text-[11px] uppercase tracking-wider text-neutral-400 mb-1.5">
                Password
              </label>
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-lg border border-neutral-800 bg-[#080808] px-3 py-2 font-mono text-sm text-white focus:border-white/50 focus:outline-none focus:ring-1 focus:ring-white/20 transition"
                required
              />
            </div>

            {error && (
              <div className="rounded-lg border border-dashed border-neutral-500 bg-[#0a0a0a] px-3 py-2 font-mono text-xs text-neutral-200">
                [ERR] {error}
              </div>
            )}

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-lg bg-white hover:bg-neutral-200 disabled:opacity-40 py-2.5 font-mono text-xs font-semibold text-black transition"
            >
              {loading
                ? "authenticating..."
                : mode === "login"
                ? "Enter Workbench ->"
                : "Create Account ->"}
            </button>
          </form>

          <p className="mt-5 font-mono text-[10px] text-neutral-600 text-center">
            demo: <span className="text-neutral-400">demo@goassist.dev</span> /{" "}
            <span className="text-neutral-400">GoAssist2025!</span>
          </p>
        </div>
      </div>
    </div>
  );
}
