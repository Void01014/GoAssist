/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        godot: {
          bg: "#0b0f17",
          panel: "#111827",
          border: "#1f2937",
          accent: "#478cbf",
          mint: "#34d399"
        }
      }
    }
  },
  plugins: []
};
