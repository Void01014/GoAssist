import { useState } from "react";
import { ShieldCheck } from "lucide-react";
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
    <div className="min-h-screen flex items-center justify-center bg-[#0b0f17] px-4">
      <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900/90 p-7 shadow-2xl">
        <div className="flex items-center gap-3 mb-5">
          <div className="h-10 w-10 rounded-xl bg-sky-500/15 border border-sky-500/30 flex items-center justify-center text-sky-400">
            <ShieldCheck className="w-5 h-5" />
          </div>
          <div>
            <h1 className="text-lg font-semibold text-white">GoAssist Console</h1>
            <p className="text-xs text-slate-400">Godot 4 Multi-Agent AI Assistant (JWT Auth)</p>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-1 rounded-lg bg-slate-950 p-1 mb-5 text-xs font-medium">
          <button
            type="button"
            onClick={() => setMode("login")}
            className={`py-1.5 rounded-md transition ${
              mode === "login" ? "bg-sky-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            Sign In
          </button>
          <button
            type="button"
            onClick={() => setMode("register")}
            className={`py-1.5 rounded-md transition ${
              mode === "register" ? "bg-sky-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            Register
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {mode === "register" && (
            <div>
              <label className="block text-xs text-slate-400 mb-1">Full Name</label>
              <input
                type="text"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-sky-500 focus:outline-none"
                required
              />
            </div>
          )}
          <div>
            <label className="block text-xs text-slate-400 mb-1">Email</label>
            <input
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-sky-500 focus:outline-none"
              required
            />
          </div>
          <div>
            <label className="block text-xs text-slate-400 mb-1">Password</label>
            <input
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-sky-500 focus:outline-none"
              required
            />
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={loading}
            className="w-full rounded-lg bg-sky-600 hover:bg-sky-500 disabled:opacity-50 py-2.5 text-sm font-medium text-white transition"
          >
            {loading ? "Authenticating..." : mode === "login" ? "Sign In to Workbench" : "Create Account"}
          </button>
        </form>

        <p className="mt-4 text-[11px] text-slate-500 text-center">
          Demo account pre-seeded: <span className="text-slate-300">demo@goassist.dev</span> /{" "}
          <span className="text-slate-300">GoAssist2025!</span>
        </p>
      </div>
    </div>
  );
}
