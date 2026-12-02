/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,jsx,ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        // Strict 60-30-10 Palette
        forest: {
          950: "#0b160e", // Deepest shadow / background base
          900: "#132519", // Deep container base
          800: "#1F3D28", // 60% Primary Forest Green
          700: "#2B5237", // Card container hover / borders
          600: "#396B48",
        },
        sand: {
          50: "#FCFBF8",
          100: "#F6F1E7",
          200: "#E8DCC4", // 30% Secondary Sand Beige (text, borders, cards)
          300: "#D8C7A5",
          400: "#BEA77B",
          muted: "rgba(232, 220, 196, 0.65)",
        },
        purple: {
          neon: "#885CF6", // 10% Accent Electric Purple
          glow: "rgba(136, 92, 246, 0.4)",
          bright: "#A78BFA",
          dark: "#6D28D9",
        },
      },
      fontFamily: {
        sans: [
          "-apple-system",
          "BlinkMacSystemFont",
          "'SF Pro Display'",
          "'SF Pro Text'",
          "'Inter'",
          "system-ui",
          "sans-serif",
        ],
        mono: [
          "'SF Mono'",
          "'JetBrains Mono'",
          "'Fira Code'",
          "monospace",
        ],
      },
      boxShadow: {
        "glow-purple": "0 0 25px -5px rgba(136, 92, 246, 0.5), 0 0 10px -2px rgba(136, 92, 246, 0.3)",
        "glow-purple-lg": "0 0 50px -10px rgba(136, 92, 246, 0.6)",
        "glass": "0 8px 32px 0 rgba(11, 22, 14, 0.37)",
        "inner-glow": "inset 0 1px 1px 0 rgba(232, 220, 196, 0.15)",
      },
      backdropBlur: {
        xs: "3px",
      },
      animation: {
        "pulse-slow": "pulse 4s cubic-bezier(0.4, 0, 0.6, 1) infinite",
        "float": "float 6s ease-in-out infinite",
      },
      keyframes: {
        float: {
          "0%, 100%": { transform: "translateY(0)" },
          "50%": { transform: "translateY(-6px)" },
        },
      },
    },
  },
  plugins: [],
};
