/** @type {import('tailwindcss').Config} */
module.exports = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        ink: { 950: "#060b16", 900: "#0a1222", 850: "#0e1729", 800: "#121d33", 700: "#1b2944", 600: "#2a3b5c", 400: "#7d8cab", 300: "#a9b5cc", 200: "#cfd7e6" },
        nexus: { blue: "#3b82f6", electric: "#4f8cff", teal: "#14b8a6", gain: "#10b981", loss: "#e0606b", caution: "#f59e0b" },
      },
      fontFamily: { sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"] },
    },
  },
  plugins: [],
};
