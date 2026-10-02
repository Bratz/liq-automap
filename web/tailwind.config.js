/** The theme of the sibling vam-portal (its tailwind.config.js and design-system/variables.css),
 *  so the two read as one product family: same palette, type scale, radii and elevation.
 *  One addition: an `lg` breakpoint, below which the side rail stacks above the workspace. */
export default {
  darkMode: 'class', // useThemeMode sets `dark` on <html>
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    screens: { lg: '1024px', xl: '1280px', '2xl': '1536px' },
    // The only font sizes: size + line-height. Weight and colour come from the semantic classes in index.css.
    fontSize: {
      caption: ['0.75rem', { lineHeight: '1rem' }],
      'body-sm': ['0.875rem', { lineHeight: '1.25rem' }],
      body: ['1rem', { lineHeight: '1.5rem' }],
      'body-lg': ['1.125rem', { lineHeight: '1.75rem' }],
      'heading-sm': ['1.25rem', { lineHeight: '1.75rem' }],
      'heading-md': ['1.5rem', { lineHeight: '2rem' }],
      'heading-lg': ['1.875rem', { lineHeight: '2.25rem' }],
    },
    // The only radii: 4 checkboxes and chips, 8 small tags, 12 controls and surfaces, full for pills.
    borderRadius: { none: '0', sm: '0.25rem', md: '0.5rem', lg: '0.75rem', full: '9999px' },
    boxShadow: {
      none: 'none',
      DEFAULT: 'var(--shadow-rest)',
      sm: 'var(--shadow-rest)',
      md: 'var(--shadow-hover)',
      lg: 'var(--shadow-popover)',
      xl: 'var(--shadow-modal)',
    },
    extend: {
      colors: {
        // surfaces and borders switch with the theme on their own (variables.css): no dark: pair needed
        surface: {
          page: 'rgb(var(--surface-page) / <alpha-value>)',
          card: 'rgb(var(--surface-card) / <alpha-value>)',
          muted: 'rgb(var(--surface-muted) / <alpha-value>)',
        },
        edge: {
          DEFAULT: 'rgb(var(--edge) / <alpha-value>)',
          subtle: 'rgb(var(--edge-subtle) / <alpha-value>)',
          strong: 'rgb(var(--edge-strong) / <alpha-value>)',
        },
        primary: { 50: '#f4f4f4', 100: '#e5e6e6', 200: '#cfd0d0', 300: '#b5b6b7', 400: '#999b9d', 500: '#818385', 600: '#6b6d70', 700: '#595b5e', 800: '#4c5c68', 900: '#46494c', 950: '#3f4a54' },
        accent: { 50: '#f1f8f9', 100: '#dfeef2', 200: '#c3dfe7', 300: '#a3ced9', 400: '#81bccb', 500: '#1985a1', 600: '#177891', 700: '#146b80', 800: '#115b6d', 900: '#0e4b5a' },
        neutral: { 50: '#f2f2f3', 100: '#e9e9ea', 200: '#dcdcdd', 300: '#c5c3c6', 400: '#b0aeb1', 500: '#5d6165', 600: '#54585c', 700: '#4c4f52', 800: '#343638', 900: '#252627', 950: '#1a1a1b' },
        success: { 50: '#f2f6f5', 100: '#e1eae7', 200: '#c7d8d3', 300: '#a4c0b7', 400: '#7da698', 500: '#578b7a', 600: '#3d7965', 700: '#276a54', 800: '#205745', 900: '#194537' },
        warning: { 50: '#f8f5f1', 100: '#efe9de', 200: '#e1d5c2', 300: '#cebc9c', 400: '#b99f72', 500: '#a48248', 600: '#966f2c', 700: '#8a5f14', 800: '#714e10', 900: '#5a3e0d' },
        error: { 50: '#faf4f3', 100: '#f3e5e4', 200: '#e8cecc', 300: '#dab0ad', 400: '#cb8f8a', 500: '#bb6d67', 600: '#b15750', 700: '#a8443c', 800: '#8a3831', 900: '#6d2c27' },
      },
      fontFamily: {
        sans: ['"Geist"', 'system-ui', '-apple-system', '"Segoe UI"', 'sans-serif'],
        mono: ['"Geist Mono"', 'ui-monospace', 'Menlo', 'monospace'],
      },
    },
  },
};
