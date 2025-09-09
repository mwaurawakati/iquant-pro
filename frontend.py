import numpy as np
import pandas as pd
import streamlit as st

# Import components from the streamlit-shadcn-ui library
import streamlit_shadcn_ui as ui

# Assuming card_container might be a local component or need special handling,
# we'll rely on standard Streamlit layout or styled divs for containers for now.
# If card_container is part of streamlit_shadcn_ui or another library you know,
# you would import it here:
# from local_components import card_container # Example if it's local

# Configure Streamlit page
# Use wide layout and set an initial page title and icon
st.set_page_config(
    layout="wide", page_title="Unicorn 1B (Shadcn UI Mimic)", page_icon="🦄"
)


# --- Inject Custom CSS for Styling ---
# We still inject the full provided CSS to define the theme variables, font-face, etc.
# The streamlit-shadcn-ui components should pick up these variables.
# We also include Streamlit-specific overrides for elements not covered by the library
# and for general layout/background.
st.markdown(
    """
<style>
/* =================================== */
/* START: FULL PROVIDED CSS BLOCK      */
/* =================================== */

@font-face {
  font-family:Geist;
  font-style:normal;
  font-weight:100 900;
  font-display:swap;
  /* !!! IMPORTANT !!! */
  /* These URLs are PLACEHOLDERS from the original site. */
  /* For Geist font to work, you need to host these .woff2 files */
  /* and replace these src paths with valid public URLs to YOUR hosted files. */
  /* Otherwise, the browser will use fallback fonts. */
  src:url(/_next/static/media/8d697b304b401681-s.woff2) format("woff2");
  unicode-range:u+0301, u+0400-045f, u+0490-0491, u+04b0-04b1, u+2116;
}
@font-face {
  font-family:Geist;
  font-style:normal;
  font-weight:100 900;
  font-display:swap;
  /* !!! IMPORTANT !!! */
  /* PLACEHOLDER URLS - REPLACE ME */
  src:url(/_next/static/media/ba015fad6dcf6784-s.woff2) format("woff2");
  unicode-range:u+0100-02ba, u+02bd-02c5, u+02c7-02cc, u+02ce-02d7, u+02dd-02ff, u+0304, u+0308, u+0329, u+1d00-1dbf, u+1e00-1e9f, u+1ef2-1eff, u+2020, u+20a0-20ab, u+20ad-20c0, u+2113, u+2c60-2c7f, u+a720-a7ff;
}
@font-face {
  font-family:Geist;
  font-style:normal;
  font-weight:100 900;
  font-display:swap;
  /* !!! IMPORTANT !!! */
  /* PLACEHOLDER URLS - REPLACE ME */
  src:url(/_next/static/media/569ce4b8f30dc480-s.p.woff2) format("woff2");
  unicode-range:u+00??, u+0131, u+0152-0153, u+02bb-02bc, u+02c6, u+02da, u+02dc, u+0304, u+0308, u+0329, u+2000-206f, u+20ac, u+2122, u+2191, u+2193, u+2212, u+2215, u+feff, u+fffd;
}
@font-face {
  font-family:Geist Fallback;
  src:local("Arial");
  ascent-override:95.94%;
  descent-override:28.16%;
  line-gap-override:0.00%;
  size-adjust:104.76%
}
.__variable_5cfdac { --font-geist-sans:"Geist","Geist Fallback" }

@font-face {
  font-family:Geist Mono;
  font-style:normal;
  font-weight:100 900;
  font-display:swap;
  /* !!! IMPORTANT !!! */
  /* PLACEHOLDER URLS - REPLACE ME */
  src:url(/_next/static/media/9610d9e46709d722-s.woff2) format("woff2");
  unicode-range:u+0301, u+0400-045f, u+0490-0491, u+04b0-04b1, u+2116;
}
@font-face {
  font-family:Geist Mono;
  font-style:normal;
  font-weight:100 900;
  font-display:swap;
  /* !!! IMPORTANT !!! */
  /* PLACEHOLDER URLS - REPLACE ME */
  src:url(/_next/static/media/747892c23ea88013-s.woff2) format("woff2");
  unicode-range:u+0100-02ba, u+02bd-02c5, u+02c7-02cc, u+02ce-02d7, u+02dd-02ff, u+0304, u+0308, u+0329, u+1d00-1dbf, u+1e00-1e9f, u+1ef2-1eff, u+2020, u+20a0-20ab, u+20ad-20c0, u+2113, u+2c60-2c7f, u+a720-a7ff;
}
@font-face {
  font-family:Geist Mono;
  font-style:normal;
  font-weight:100 900;
  font-display:swap;
  /* !!! IMPORTANT !!! */
  /* PLACEHOLDER URLS - REPLACE ME */
  src:url(/_next/static/media/93f479601ee12b01-s.p.woff2) format("woff2");
  unicode-range:u+00??, u+0131, u+0152-0153, u+02bb-02bc, u+02c6, u+02da, u+02dc, u+0304, u+0308, u+0329, u+2000-206f, u+20ac, u+2122, u+2191, u+2193, u+2212, u+2215, u+feff, u+fffd;
}
@font-face {
  font-family:Geist Mono Fallback;
  src:local("Arial");
  ascent-override:74.67%;
  descent-override:21.92%;
  line-gap-override:0.00%;
  size-adjust:134.59%
}
.__variable_9a8899 { --font-geist-mono:"Geist Mono","Geist Mono Fallback" }


/*! tailwindcss v4.1.6 | MIT License | https://tailwindcss.com */
/* Properties layer - mostly variable definitions */
@layer properties {
  @supports (((-webkit-hyphens:none)) and (not (margin-trim:inline))) or ((-moz-orient:inline) and (not (color:rgb(from red r g b)))) {
    *, ::backdrop, :after, :before { --tw-translate-x:0; --tw-translate-y:0; --tw-translate-z:0; --tw-rotate-x:initial; --tw-rotate-y:initial; --tw-rotate-z:initial; --tw-skew-x:initial; --tw-skew-y:initial; --tw-border-style:solid; --tw-leading:initial; --tw-font-weight:initial; --tw-tracking:initial; --tw-ordinal:initial; --tw-slashed-zero:initial; --tw-numeric-figure:initial; --tw-numeric-spacing:initial; --tw-numeric-fraction:initial; --tw-shadow:0 0 #0000; --tw-shadow-color:initial; --tw-shadow-alpha:100%; --tw-inset-shadow:0 0 #0000; --tw-inset-shadow-color:initial; --tw-inset-shadow-alpha:100%; --tw-ring-color:initial; --tw-ring-shadow:0 0 #0000; --tw-inset-ring-color:initial; --tw-inset-ring-shadow:0 0 #0000; --tw-ring-inset:initial; --tw-ring-offset-width:0px; --tw-ring-offset-color:#fff; --tw-ring-offset-shadow:0 0 #0000; --tw-outline-style:solid; --tw-blur:initial; --tw-brightness:initial; --tw-contrast:initial; --tw-grayscale:initial; --tw-hue-rotate:initial; --tw-invert:initial; --tw-opacity:initial; --tw-saturate:initial; --tw-sepia:initial; --tw-drop-shadow:initial; --tw-drop-shadow-color:initial; --tw-drop-shadow-alpha:100%; --tw-drop-shadow-size:initial; --tw-backdrop-blur:initial; --tw-backdrop-brightness:initial; --tw-backdrop-contrast:initial; --tw-backdrop-grayscale:initial; --tw-backdrop-hue-rotate:initial; --tw-backdrop-invert:initial; --tw-backdrop-opacity:initial; --tw-backdrop-saturate:initial; --tw-backdrop-sepia:initial; --tw-duration:initial; --tw-ease:initial; --tw-content:""; --tw-gradient-position:initial; --tw-gradient-from:#0000; --tw-gradient-via:#0000; --tw-gradient-to:#0000; --tw-gradient-stops:initial; --tw-gradient-via-stops:initial; --tw-gradient-from-position:0%; --tw-gradient-via-position:50%; --tw-gradient-to-position:100%
    }
  }
}
/* Theme layer - defines variables for colors, spacing, etc. */
@layer theme {
  :host,
  :root {
    --color-green-400:oklch(79.2% .209 151.711);
    --color-green-500:oklch(72.3% .219 149.579);
    --color-black:#000;
    --color-white:#fff;
    --spacing:.25rem; /* 4px */
    --container-sm:24rem;
    --container-xl:36rem;
    --text-xs:.75rem;
    --text-xs--line-height:calc(1/.75);
    --text-sm:.875rem;
    --text-sm--line-height:calc(1.25/.875);
    --text-base:1rem;
    --text-base--line-height:calc(1.5/1);
    --text-2xl:1.5rem;
    --text-2xl--line-height:calc(2/1.5);
    --text-3xl:1.875rem;
    --text-3xl--line-height:calc(2.25/1.875);
    --font-weight-normal:400;
    --font-weight-medium:500;
    --font-weight-semibold:600;
    --tracking-widest:.1em;
    --leading-tight:1.25;
    --radius-xs:.125rem;
    --ease-out:cubic-bezier(0,0,.2,1);
    --ease-in-out:cubic-bezier(.4,0,.2,1);
    --animate-pulse:pulse 2s cubic-bezier(.4,0,.6,1)infinite;
    --blur-lg:16px;
    --aspect-video:16/9;
    --default-transition-duration:.15s;
    --default-transition-timing-function:cubic-bezier(.4,0,.2,1);
    --default-font-family:var(--font-geist-sans); /* Reference to the font variable */
    --default-mono-font-family:var(--font-geist-mono);
    --color-border:var(--border); /* Alias */

    /* Define core colors used by shadcn/ui (derived from unicorn1b.fun's root) */
    --background:oklch(.145 0 0); /* Very dark */
    --foreground:oklch(.985 0 0); /* Near white */
    --card:oklch(.205 0 0); /* Slightly lighter dark for cards */
    --card-foreground:oklch(.985 0 0); /* Text on cards */
    --popover:oklch(.205 0 0);
    --popover-foreground:oklch(.985 0 0);
    --primary:oklch(.77 .11 265); /* Purple-ish */
    --primary-foreground:oklch(.205 0 0); /* Text on primary (dark) */
    --secondary:oklch(.269 0 0);
    --secondary-foreground:oklch(.985 0 0);
    --muted:oklch(.269 0 0); /* Muted background/elements */
    --muted-foreground:oklch(.708 0 0); /* Muted text */
    --accent:oklch(.77 .11 265);
    --accent-foreground:oklch(.205 0 0);
    --destructive:oklch(.704 .191 22.216);
    --border:oklch(.269 0 0/.5); /* Border color with opacity */
    --input:oklch(.269 0 0/.6); /* Input border/background with opacity */
    --ring:oklch(.77 .11 265/.7); /* Ring color with opacity */

    /* Chart colors - included for potential future use or reference */
    --chart-1:oklch(.488 .243 264.376);
    --chart-2:oklch(.696 .17 162.48);
    --chart-3:oklch(.769 .188 70.08);
    --chart-4:oklch(.627 .265 303.9);
    --chart-5:oklch(.645 .246 16.439);

    /* Sidebar related variables - not used in this simple layout */
    --sidebar:oklch(.205 0 0);
    --sidebar-foreground:oklch(.985 0 0);
    --sidebar-primary:oklch(.77 .11 265);
    --sidebar-primary-foreground:oklch(.205 0 0);
    --sidebar-accent:oklch(.77 .11 265);
    --sidebar-accent-foreground:oklch(.205 0 0);
    --sidebar-border:oklch(.269 0 0/.5);
    --sidebar-ring:oklch(.77 .11 265/.7);
  }
}
/* Base layer - applies foundational styles */
@layer base {
  *, ::backdrop, :after, :before { box-sizing:border-box; border:0 solid; margin:0; padding:0 }
  ::file-selector-button { box-sizing:border-box; border:0 solid; margin:0; padding:0 }
  /* Apply the Geist font stack and other base styles to HTML/Body/Streamlit root */
  :host, html, .stApp {
    -webkit-text-size-adjust:100%; tab-size:4; line-height:1.5;
    font-family:var(--font-geist-sans, ui-sans-serif, system-ui, sans-serif); /* Use Geist variable with fallbacks */
    font-feature-settings:var(--default-font-feature-settings,normal); font-variation-settings:var(--default-font-variation-settings,normal);
    -webkit-tap-highlight-color:transparent;
    background-color: var(--background); /* Dark background */
    color: var(--foreground); /* Light text color */
  }
  hr { height:0; color:inherit; border-top-width:1px }
  abbr:where([title]) { -webkit-text-decoration:underline dotted; text-decoration:underline dotted }
  h1, h2, h3, h4, h5, h6 { font-size:inherit; font-weight:inherit }
  a { color:inherit; -webkit-text-decoration:inherit; text-decoration:inherit }
  b, strong { font-weight:bolder }
  code, kbd, pre, samp {
    font-family:var(--font-geist-mono, ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace);
    font-feature-settings:var(--default-mono-font-feature-settings,normal);
    font-variation-settings:var(--default-mono-font-variation-settings,normal);
    font-size:1em
  }
  small { font-size:80% }
  sub, sup { vertical-align:baseline; font-size:75%; line-height:0; position:relative }
  sub { bottom:-.25em }
  sup { top:-.5em }
  table { text-indent:0; border-color:inherit; border-collapse:collapse }
  :-moz-focusring { outline:auto }
  progress { vertical-align:baseline }
  summary { display:list-item }
  menu, ol, ul { list-style:none }
  audio, canvas, embed, iframe, img, object, svg, video { vertical-align:middle; display:block }
  img, video { max-width:100%; height:auto }
  button, input, optgroup, select, textarea {
    font:inherit; font-feature-settings:inherit; font-variation-settings:inherit; letter-spacing:inherit; color:inherit; opacity:1;
    background-color:#0000; border-radius:0;
  }
  ::file-selector-button { font:inherit; font-feature-settings:inherit; font-variation-settings:inherit; letter-spacing:inherit; color:inherit; opacity:1; background-color:#0000; border-radius:0 }
  :where(select:is([multiple], [size])) optgroup { font-weight:bolder }
  :where(select:is([multiple], [size])) optgroup option { padding-inline-start:20px }
  ::file-selector-button { margin-inline-end:4px }
  ::placeholder { opacity:1 }
  @supports (not ((-webkit-appearance:-apple-pay-button))) or (contain-intrinsic-size:1px) {
    ::placeholder { color:currentColor }
    @supports (color:color-mix(in lab,red,red)) { ::placeholder { color:color-mix(in oklab,currentcolor 50%,transparent) } }
  }
  textarea { resize:vertical }
  ::-webkit-search-decoration { -webkit-appearance:none }
  ::-webkit-date-and-time-value { min-height:1lh; text-align:inherit }
  ::-webkit-datetime-edit { display:inline-flex }
  ::-webkit-datetime-edit-fields-wrapper { padding:0 }
  ::-webkit-datetime-edit, ::-webkit-datetime-edit-year-field { padding-block:0 }
  ::-webkit-datetime-edit-day-field, ::-webkit-datetime-edit-month-field { padding-block:0 }
  ::-webkit-datetime-edit-hour-field, ::-webkit-datetime-edit-minute-field { padding-block:0 }
  ::-webkit-datetime-edit-millisecond-field, ::-webkit-datetime-edit-second-field { padding-block:0 }
  ::-webkit-datetime-edit-meridiem-field { padding-block:0 }
  :-moz-ui-invalid { box-shadow:none }
  button, input:where([type=button], [type=reset], [type=submit]) { appearance:button }
  ::file-selector-button { appearance:button }
  ::-webkit-inner-spin-button, ::-webkit-outer-spin-button { height:auto }
  [hidden]:where(:not([hidden=until-found])) { display:none!important }
  * { border-color:var(--border); outline-color:var(--ring) }
  @supports (color:color-mix(in lab,red,red)) { * { outline-color:color-mix(in oklab,var(--ring)50%,transparent) } }
}
@layer components;
@layer utilities {
    /* Including all utilities from the provided CSS */
    .\@container\/card { container:card/inline-size }
    .\@container\/card-header { container:card-header/inline-size }
    .\@container\/main { container:main/inline-size }
    .pointer-events-none { pointer-events:none }
    .sr-only { clip:rect(0,0,0,0); white-space:nowrap; border-width:0; width:1px; height:1px; margin:-1px; padding:0; overflow:hidden }
    .absolute, .sr-only { position:absolute }
    .fixed { position:fixed }
    .relative { position:relative }
    .sticky { position:sticky }
    .inset-0 { inset:calc(var(--spacing)*0) }
    .inset-x-0 { inset-inline:calc(var(--spacing)*0) }
    .inset-y-0 { inset-block:calc(var(--spacing)*0) }
    .top-0 { top:calc(var(--spacing)*0) }
    .top-1\.5 { top:calc(var(--spacing)*1.5) }
    .top-3\.5 { top:calc(var(--spacing)*3.5) }
    .top-4 { top:calc(var(--spacing)*4) }
    .right-0 { right:calc(var(--spacing)*0) }
    .right-1 { right:calc(var(--spacing)*1) }
    .right-2 { right:calc(var(--spacing)*2) }
    .right-3 { right:calc(var(--spacing)*3) }
    .right-4 { right:calc(var(--spacing)*4) }
    .bottom-0 { bottom:calc(var(--spacing)*0) }
    .left-0 { left:calc(var(--spacing)*0) }
    .left-2 { left:calc(var(--spacing)*2) }
    .z-0 { z-index:0 }
    .z-10 { z-index:10 }
    .z-20 { z-index:20 }
    .z-50 { z-index:50 }
    .col-start-2 { grid-column-start:2 }
    .row-span-2 { grid-row:span 2/span 2 }
    .row-start-1 { grid-row-start:1 }
    .container { width:100% }
    @media (min-width:40rem) { .container { max-width:40rem } }
    @media (min-width:48rem) { .container { max-width:48rem } }
    @media (min-width:64rem) { .container { max-width:64rem } }
    @media (min-width:80rem) { .container { max-width:80rem } }
    @media (min-width:96rem) { .container { max-width:96rem } }
    .-mx-1 { margin-inline:calc(var(--spacing)*-1) }
    .mx-2 { margin-inline:calc(var(--spacing)*2) }
    .mx-3\.5 { margin-inline:calc(var(--spacing)*3.5) }
    .mx-auto { margin-inline:auto }
    .my-0\.5 { margin-block:calc(var(--spacing)*.5) }
    .my-1 { margin-block:calc(var(--spacing)*1) }
    .mt-4 { margin-top:calc(var(--spacing)*4) }
    .mt-6 { margin-top:calc(var(--spacing)*6) }
    .mt-8 { margin-top:calc(var(--spacing)*8) }
    .mt-auto { margin-top:auto }
    .mr-2 { margin-right:calc(var(--spacing)*2) }
    .ml-auto { margin-left:auto }
    .contents { display:contents }
    .flex { display:flex }
    .grid { display:grid }
    .hidden { display:none }
    .inline-flex { display:inline-flex }
    .table { display:table }
    .table-caption { display:table-caption }
    .table-cell { display:table-cell }
    .table-row { display:table-row }
    .aspect-auto { aspect-ratio:auto }
    .aspect-square { aspect-ratio:1 }
    .aspect-video { aspect-ratio:var(--aspect-video) }
    .size-2 { width:calc(var(--spacing)*2); height:calc(var(--spacing)*2) }
    .size-2\.5 { width:calc(var(--spacing)*2.5); height:calc(var(--spacing)*2.5) }
    .size-3 { width:calc(var(--spacing)*3); height:calc(var(--spacing)*3) }
    .size-3\.5 { width:calc(var(--spacing)*3.5); height:calc(var(--spacing)*3.5) }
    .size-4 { width:calc(var(--spacing)*4); height:calc(var(--spacing)*4) }
    .size-7 { width:calc(var(--spacing)*7); height:calc(var(--spacing)*7) }
    .size-8 { width:calc(var(--spacing)*8); height:calc(var(--spacing)*8) }
    .size-9 { width:calc(var(--spacing)*9); height:calc(var(--spacing)*9) }
    .size-full { width:100%; height:100% }
    .h-2 { height:calc(var(--spacing)*2) }
    .h-2\.5 { height:calc(var(--spacing)*2.5) }
    .h-4 { height:calc(var(--spacing)*4) }
    .h-5 { height:calc(var(--spacing)*5) }
    .h-6 { height:calc(var(--spacing)*6) }
    .h-7 { height:calc(var(--spacing)*7) }
    .h-8 { height:calc(var(--spacing)*8) }
    .h-9 { height:calc(var(--spacing)*9) }
    .h-10 { height:calc(var(--spacing)*10) }
    .h-11 { height:calc(var(--spacing)*11) }
    .h-12 { height:calc(var(--spacing)*12) }
    .h-16 { height:calc(var(--spacing)*16) }
    .h-24 { height:calc(var(--spacing)*24) }
    .h-\[250px\] { height:250px }
    .h-\[calc\(100\%-1px\)\] { height:calc(100% - 1px) }
    .h-\[var\(--radix-select-trigger-height\)\] { height:var(--radix-select-trigger-height) }
    .h-auto { height:auto }
    .h-full { height:100% }
    .h-px { height:1px }
    .h-svh { height:100svh }
    .max-h-\(--radix-dropdown-menu-content-available-height\) { max-height:var(--radix-dropdown-menu-content-available-height) }
    .max-h-\(--radix-select-content-available-height\) { max-height:var(--radix-select-content-available-height) }
    .min-h-0 { min-height:calc(var(--spacing)*0) }
    .min-h-screen { min-height:100vh }
    .min-h-svh { min-height:100svh }
    .w-\(--sidebar-width\) { width:var(--sidebar-width) }
    .w-0 { width:calc(var(--spacing)*0) }
    .w-1 { width:calc(var(--spacing)*1) }
    .w-2 { width:calc(var(--spacing)*2) }
    .w-2\.5 { width:calc(var(--spacing)*2.5) }
    .w-3\/4 { width:75% }
    .w-4 { width:calc(var(--spacing)*4) }
    .w-5 { width:calc(var(--spacing)*5) }
    .w-6 { width:calc(var(--spacing)*6) }
    .w-7 { width:calc(var(--spacing)*7) }
    .w-8 { width:calc(var(--spacing)*8) }
    .w-9 { width:calc(var(--spacing)*9) }
    .w-10 { width:calc(var(--spacing)*10) }
    .w-11 { width:calc(var(--spacing)*11) }
    .w-16 { width:calc(var(--spacing)*16) }
    .w-20 { width:calc(var(--spacing)*20) }
    .w-24 { width:calc(var(--spacing)*24) }
    .w-32 { width:calc(var(--spacing)*32) }
    .w-38 { width:calc(var(--spacing)*38) }
    .w-40 { width:calc(var(--spacing)*40) }
    .w-56 { width:calc(var(--spacing)*56) }
    .w-\[100px\] { width:100px }
    .w-auto { width:auto }
    .w-fit { width:fit-content }
    .w-full { width:100% }
    .max-w-\(--skeleton-width\) { max-width:var(--skeleton-width) }
    .max-w-xl { max-width:var(--container-xl) }
    .min-w-0 { min-width:calc(var(--spacing)*0) }
    .min-w-5 { min-width:calc(var(--spacing)*5) }
    .min-w-8 { min-width:calc(var(--spacing)*8) }
    .min-w-9 { min-width:calc(var(--spacing)*9) }
    .min-w-10 { min-width:calc(var(--spacing)*10) }
    .min-w-\[8rem\] { min-width:8rem }
    .min-w-\[var\(--radix-select-trigger-width\)\] { min-width:var(--radix-select-trigger-width) }
    .flex-1 { flex:1 }
    .shrink-0 { flex-shrink:0 }
    .flex-grow { flex-grow:1 }
    .caption-bottom { caption-side:bottom }
    .origin-\(--radix-dropdown-menu-content-transform-origin\) { transform-origin:var(--radix-dropdown-menu-content-transform-origin) }
    .origin-\(--radix-select-content-transform-origin\) { transform-origin:var(--radix-select-content-transform-origin) }
    .origin-\(--radix-tooltip-content-transform-origin\) { transform-origin:var(--radix-tooltip-content-transform-origin) }
    .-translate-x-1\/2 { --tw-translate-x:calc(calc(1/2*100%)*-1) }
    .-translate-x-1\/2, .-translate-x-px { translate:var(--tw-translate-x)var(--tw-translate-y) }
    .-translate-x-px { --tw-translate-x:-1px }
    .translate-x-px { --tw-translate-x:1px; translate:var(--tw-translate-x)var(--tw-translate-y) }
    .translate-y-\[calc\(-50\%_-_2px\)\] { --tw-translate-y:calc(-50% - 2px); translate:var(--tw-translate-x)var(--tw-translate-y) }
    .rotate-45 { rotate:45deg }
    .transform { transform:var(--tw-rotate-x,)var(--tw-rotate-y,)var(--tw-rotate-z,)var(--tw-skew-x,)var(--tw-skew-y,) }
    .animate-in { animation:enter var(--tw-duration,.15s)var(--tw-ease,ease) }
    .animate-pulse { animation:var(--animate-pulse) }
    .cursor-default { cursor:default }
    .scroll-my-1 { scroll-margin-block:calc(var(--spacing)*1) }
    .auto-rows-min { grid-auto-rows:min-content }
    .grid-cols-2 { grid-template-columns:repeat(2,minmax(0,1fr)) }
    .grid-rows-\[auto_auto\] { grid-template-rows:auto auto }
    .flex-col { flex-direction:column }
    .flex-wrap { flex-wrap:wrap }
    .items-center { align-items:center }
    .items-end { align-items:flex-end }
    .items-start { align-items:flex-start }
    .items-stretch { align-items:stretch }
    .justify-between { justify-content:space-between }
    .justify-center { justify-content:center }
    .justify-start { justify-content:flex-start }
    .gap-1 { gap:calc(var(--spacing)*1) }
    .gap-1\.5 { gap:calc(var(--spacing)*1.5) }
    .gap-2 { gap:calc(var(--spacing)*2) }
    .gap-3 { gap:calc(var(--spacing)*3) }
    .gap-4 { gap:calc(var(--spacing)*4) }
    .gap-6 { gap:calc(var(--spacing)*6) }
    .gap-8 { gap:calc(var(--spacing)*8) }
    .gap-x-3 { column-gap:calc(var(--spacing)*3) }
    .self-start { align-self:flex-start }
    .justify-self-end { justify-self:flex-end }
    .truncate { text-overflow:ellipsis; white-space:nowrap; overflow:hidden }
    .overflow-auto { overflow:auto }
    .overflow-hidden { overflow:hidden }
    .overflow-x-auto { overflow-x:auto }
    .overflow-x-hidden { overflow-x:hidden }
    .overflow-y-auto { overflow-y:auto }
    .rounded-\[2px\] { border-radius:2px }
    .rounded-\[4px\] { border-radius:4px }
    .rounded-full { border-radius:3.40282e+38px }
    .rounded-lg { border-radius:var(--radius) }
    .rounded-md { border-radius:calc(var(--radius) - 2px) }
    .rounded-none { border-radius:0 }
    .rounded-sm { border-radius:calc(var(--radius) - 4px) }
    .rounded-xl { border-radius:calc(var(--radius) + 4px) }
    .rounded-xs { border-radius:var(--radius-xs) }
    .border { border-style:var(--tw-border-style); border-width:1px }
    .border-\[1\.5px\] { border-style:var(--tw-border-style); border-width:1.5px }
    .border-t { border-top-style:var(--tw-border-style); border-top-width:1px }
    .border-r { border-right-style:var(--tw-border-style); border-right-width:1px }
    .border-b { border-bottom-style:var(--tw-border-style); border-bottom-width:1px }
    .border-l { border-left-style:var(--tw-border-style); border-left-width:1px }
    .border-dashed { --tw-border-style:dashed; border-style:dashed }
    .border-\(--color-border\) { border-color:var(--color-border) }
    .border-border, .border-border\/40 { border-color:var(--border) }
    @supports (color:color-mix(in lab,red,red)) { .border-border\/40 { border-color:color-mix(in oklab,var(--border)40%,transparent) } }
    .border-border\/50 { border-color:var(--border) }
    @supports (color:color-mix(in lab,red,red)) { .border-border\/50 { border-color:color-mix(in oklab,var(--border)50%,transparent) } }
    .border-input { border-color:var(--input) }
    .border-sidebar-border { border-color:var(--sidebar-border) }
    .border-transparent { border-color:#0000 }
    .bg-\(--color-bg\) { background-color:var(--color-bg) }
    .bg-accent { background-color:var(--accent) }
    .bg-background, .bg-background\/90 { background-color:var(--background) }
    @supports (color:color-mix(in lab,red,red)) { .bg-background\/90 { background-color:color-mix(in oklab,var(--background)90%,transparent) } }
    .bg-black\/50 { background-color:#00000080 }
    @supports (color:color-mix(in lab,red,red)) { .bg-black\/50 { background-color:color-mix(in oklab,var(--color-black)50%,transparent) } }
    .bg-border { background-color:var(--border) }
    .bg-card { background-color:var(--card) }
    .bg-destructive { background-color:var(--destructive) }
    .bg-muted, .bg-muted\/50 { background-color:var(--muted) }
    @supports (color:color-mix(in lab,red,red)) { .bg-muted\/50 { background-color:color-mix(in oklab,var(--muted)50%,transparent) } }
    .bg-popover { background-color:var(--popover) }
    .bg-primary { background-color:var(--primary) }
    .bg-secondary { background-color:var(--secondary) }
    .bg-sidebar { background-color:var(--sidebar) }
    .bg-sidebar-border { background-color:var(--sidebar-border) }
    .bg-transparent { background-color:#0000 }
    .fill-current { fill:currentColor }
    .fill-green-500 { fill:var(--color-green-500) }
    .fill-primary { fill:var(--primary) }
    .object-contain { object-fit:contain }
    .p-0 { padding:calc(var(--spacing)*0) }
    .p-1 { padding:calc(var(--spacing)*1) }
    .p-2 { padding:calc(var(--spacing)*2) }
    .p-4 { padding:calc(var(--spacing)*4) }
    .p-\[3px\] { padding:3px }
    .px-0 { padding-inline:calc(var(--spacing)*0) }
    .px-1 { padding-inline:calc(var(--spacing)*1) }
    .px-1\.5 { padding-inline:calc(var(--spacing)*1.5) }
    .px-2 { padding-inline:calc(var(--spacing)*2) }
    .px-2\.5 { padding-inline:calc(var(--spacing)*2.5) }
    .px-3 { padding-inline:calc(var(--spacing)*3) }
    .px-4 { padding-inline:calc(var(--spacing)*4) }
    .px-6 { padding-inline:calc(var(--spacing)*6) }
    .py-0\.5 { padding-block:calc(var(--spacing)*.5) }
    .py-1 { padding-block:calc(var(--spacing)*1) }
    .py-1\.5 { padding-block:calc(var(--spacing)*1.5) }
    .py-2 { padding-block:calc(var(--spacing)*2) }
    .py-4 { padding-block:calc(var(--spacing)*4) }
    .py-6 { padding-block:calc(var(--spacing)*6) }
    .py-8 { padding-block:calc(var(--spacing)*8) }
    .pt-3 { padding-top:calc(var(--spacing)*3) }
    .pt-4 { padding-top:calc(var(--spacing)*4) }
    .pr-2 { padding-right:calc(var(--spacing)*2) }
    .pr-8 { padding-right:calc(var(--spacing)*8) }
    .pb-2 { padding-bottom:calc(var(--spacing)*2) }
    .pb-3 { padding-bottom:calc(var(--spacing)*3) }
    .pl-2 { padding-left:calc(var(--spacing)*2) }
    .pl-8 { padding-left:calc(var(--spacing)*8) }
    .text-center { text-align:center }
    .text-left { text-align:left }
    .text-right { text-align:right }
    .align-middle { vertical-align:middle }
    .font-mono { font-family:var(--font-geist-mono) }
    .text-2xl { font-size:var(--text-2xl); line-height:var(--tw-leading,var(--text-2xl--line-height)) }
    .text-base { font-size:var(--text-base); line-height:var(--tw-leading,var(--text-base--line-height)) }
    .text-sm { font-size:var(--text-sm); line-height:var(--tw-leading,var(--text-sm--line-height)) }
    .text-xs { font-size:var(--text-xs); line-height:var(--tw-leading,var(--text-xs--line-height)) }
    .text-\[10px\] { font-size:10px }
    .leading-none { --tw-leading:1; line-height:1 }
    .leading-tight { --tw-leading:var(--leading-tight); line-height:var(--leading-tight) }
    .font-medium { --tw-font-weight:var(--font-weight-medium); font-weight:var(--font-weight-medium) }
    .font-normal { --tw-font-weight:var(--font-weight-normal); font-weight:var(--font-weight-normal) }
    .font-semibold { --tw-font-weight:var(--font-weight-semibold); font-weight:var(--font-weight-semibold) }
    .tracking-widest { --tw-tracking:var(--tracking-widest); letter-spacing:var(--tracking-widest) }
    .text-balance { text-wrap:balance }
    .break-words { overflow-wrap:break-word }
    .whitespace-nowrap { white-space:nowrap }
    .text-card-foreground { color:var(--card-foreground) }
    .text-current { color:currentColor }
    .text-foreground { color:var(--foreground) }
    .text-green-500 { color:var(--color-green-500) }
    .text-muted-foreground { color:var(--muted-foreground) }
    .text-popover-foreground { color:var(--popover-foreground) }
    .text-primary { color:var(--primary) }
    .text-primary-foreground { color:var(--primary-foreground) }
    .text-secondary-foreground { color:var(--secondary-foreground) }
    .text-sidebar-foreground, .text-sidebar-foreground\/70 { color:var(--sidebar-foreground) }
    @supports (color:color-mix(in lab,red,red)) { .text-sidebar-foreground\/70 { color:color-mix(in oklab,var(--sidebar-foreground)70%,transparent) } }
    .text-white { color:var(--color-white) }
    .capitalize { text-transform:capitalize }
    .tabular-nums { --tw-numeric-spacing:tabular-nums; font-variant-numeric:var(--tw-ordinal,)var(--tw-slashed-zero,)var(--tw-numeric-figure,)var(--tw-numeric-spacing,)var(--tw-numeric-fraction,) }
    .underline-offset-4 { text-underline-offset:4px }
    .antialiased { -webkit-font-smoothing:antialiased; -moz-osx-font-smoothing:grayscale }
    .opacity-50 { opacity:.5 }
    .opacity-70 { opacity:.7 }
    .shadow-\[0_0_0_1px_hsl\(var\(--sidebar-border\)\)\] { --tw-shadow:0 0 0 1px var(--tw-shadow-color,hsl(var(--sidebar-border))) }
    .shadow-\[0_0_0_1px_hsl\(var\(--sidebar-border\)\)\], .shadow-lg { box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) }
    .shadow-lg { --tw-shadow:0 10px 15px -3px var(--tw-shadow-color,#0000001a),0 4px 6px -4px var(--tw-shadow-color,#0000001a) }
    .shadow-md { --tw-shadow:0 4px 6px -1px var(--tw-shadow-color,#0000001a),0 2px 4px -2px var(--tw-shadow-color,#0000001a) }
    .shadow-md, .shadow-none { box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) }
    .shadow-none { --tw-shadow:0 0 #0000 }
    .shadow-sm { --tw-shadow:0 1px 3px 0 var(--tw-shadow-color,#0000001a),0 1px 2px -1px var(--tw-shadow-color,#0000001a) }
    .shadow-sm, .shadow-xl { box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) }
    .shadow-xl { --tw-shadow:0 20px 25px -5px var(--tw-shadow-color,#0000001a),0 8px 10px -6px var(--tw-shadow-color,#0000001a) }
    .shadow-xs { --tw-shadow:0 1px 2px 0 var(--tw-shadow-color,#0000000d) }
    .ring, .shadow-xs { box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) }
    .ring { --tw-ring-shadow:var(--tw-ring-inset,)0 0 0 calc(1px + var(--tw-ring-offset-width))var(--tw-ring-color,currentcolor) }
    .ring-sidebar-ring { --tw-ring-color:var(--sidebar-ring) }
    .ring-offset-background { --tw-ring-offset-color:var(--background) }
    .outline-hidden { --tw-outline-style:none; outline-style:none }
    @media (forced-colors:active) { .outline-hidden { outline-offset:2px; outline:2px solid #0000 } }
    .outline { outline-style:var(--tw-outline-style); outline-width:1px }
    .grayscale { --tw-grayscale:grayscale(100%); filter:var(--tw-blur,)var(--tw-brightness,)var(--tw-contrast,)var(--tw-grayscale,)var(--tw-hue-rotate,)var(--tw-invert,)var(--tw-saturate,)var(--tw-sepia,)var(--tw-drop-shadow,) }
    .backdrop-blur-lg { --tw-backdrop-blur:blur(var(--blur-lg)); -webkit-backdrop-filter:var(--tw-backdrop-blur,)var(--tw-backdrop-brightness,)var(--tw-backdrop-contrast,)var(--tw-backdrop-grayscale,)var(--tw-backdrop-hue-rotate,)var(--tw-backdrop-invert,)var(--tw-backdrop-opacity,)var(--tw-backdrop-saturate,)var(--tw-backdrop-sepia,); backdrop-filter:var(--tw-backdrop-blur,)var(--tw-backdrop-brightness,)var(--tw-backdrop-contrast,)var(--tw-backdrop-grayscale,)var(--tw-backdrop-hue-rotate,)var(--tw-backdrop-invert,)var(--tw-backdrop-opacity,)var(--tw-backdrop-saturate,)var(--tw-backdrop-sepia,) }
    .transition { transition-property:color,background-color,border-color,outline-color,text-decoration-color,fill,stroke,--tw-gradient-from,--tw-gradient-via,--tw-gradient-to,opacity,box-shadow,transform,translate,scale,rotate,filter,-webkit-backdrop-filter,backdrop-filter,display,visibility,content-visibility,overlay,pointer-events; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-\[color\,box-shadow\] { transition-property:color,box-shadow; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-\[left\,right\,width\] { transition-property:left,right,width; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-\[margin\,opacity\] { transition-property:margin,opacity; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-\[width\,height\,padding\] { transition-property:width,height,padding; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-\[width\] { transition-property:width; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-all { transition-property:all; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-colors { transition-property:color,background-color,border-color,outline-color,text-decoration-color,fill,stroke,--tw-gradient-from,--tw-gradient-via,--tw-gradient-to; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-opacity { transition-property:opacity; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-shadow { transition-property:box-shadow; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-transform { transition-property:transform,translate,scale,rotate; transition-timing-function:var(--tw-ease,var(--default-transition-timing-function)); transition-duration:var(--tw-duration,var(--default-transition-duration)) }
    .transition-none { transition-property:none }
    .duration-200 { --tw-duration:.2s; transition-duration:.2s }
    .ease-in-out { --tw-ease:var(--ease-in-out); transition-timing-function:var(--ease-in-out) }
    .ease-linear { --tw-ease:linear; transition-timing-function:linear }
    .ease-out { --tw-ease:var(--ease-out); transition-timing-function:var(--ease-out) }
    .fade-in-0 { --tw-enter-opacity:0 }
    .outline-none { --tw-outline-style:none; outline-style:none }
    .select-none { -webkit-user-select:none; user-select:none }
    .zoom-in-95 { --tw-enter-scale:.95 }
    .group-focus-within\/menu-item\:opacity-100:is(:where(.group\/menu-item):focus-within *) { opacity:1 }
    @media (hover:hover) { .group-hover\/menu-item\:opacity-100:is(:where(.group\/menu-item):hover *) { opacity:1 } }
    .group-has-data-\[sidebar\=menu-action\]\/menu-item\:pr-8:is(:where(.group\/menu-item):has([data-sidebar=menu-action]) *) { padding-right:calc(var(--spacing)*8) }
    .group-data-\[collapsible\=icon\]\:-mt-8:is(:where(.group)[data-collapsible=icon] *) { margin-top:calc(var(--spacing)*-8) }
    .group-data-\[collapsible\=icon\]\:hidden:is(:where(.group)[data-collapsible=icon] *) { display:none }
    .group-data-\[collapsible\=icon\]\:size-8\!:is(:where(.group)[data-collapsible=icon] *) { width:calc(var(--spacing)*8)!important; height:calc(var(--spacing)*8)!important }
    .group-data-\[collapsible\=icon\]\:w-\(--sidebar-width-icon\):is(:where(.group)[data-collapsible=icon] *) { width:var(--sidebar-width-icon) }
    .group-data-\[collapsible\=icon\]\:w-\[calc\(var\(--sidebar-width-icon\)\+\(--spacing\(4\)\)\)\]:is(:where(.group)[data-collapsible=icon] *) { width:calc(var(--sidebar-width-icon) + (calc(var(--spacing)*4))) }
    .group-data-\[collapsible\=icon\]\:w-\[calc\(var\(--sidebar-width-icon\)\+\(--spacing\(4\)\)\+2px\)\]:is(:where(.group)[data-collapsible=icon] *) { width:calc(var(--sidebar-width-icon) + (calc(var(--spacing)*4)) + 2px) }
    .group-data-\[collapsible\=icon\]\:overflow-hidden:is(:where(.group)[data-collapsible=icon] *) { overflow:hidden }
    .group-data-\[collapsible\=icon\]\:p-0\!:is(:where(.group)[data-collapsible=icon] *) { padding:calc(var(--spacing)*0)!important }
    .group-data-\[collapsible\=icon\]\:p-2\!:is(:where(.group)[data-collapsible=icon] *) { padding:calc(var(--spacing)*2)!important }
    .group-data-\[collapsible\=icon\]\:opacity-0:is(:where(.group)[data-collapsible=icon] *) { opacity:0 }
    .group-data-\[collapsible\=offcanvas\]\:right-\[calc\(var\(--sidebar-width\)\*-1\)\]:is(:where(.group)[data-collapsible=offcanvas] *) { right:calc(var(--sidebar-width)*-1) }
    .group-data-\[collapsible\=offcanvas\]\:left-\[calc\(var\(--sidebar-width\)\*-1\)\]:is(:where(.group)[data-collapsible=offcanvas] *) { left:calc(var(--sidebar-width)*-1) }
    .group-data-\[collapsible\=offcanvas\]\:w-0:is(:where(.group)[data-collapsible=offcanvas] *) { width:calc(var(--spacing)*0) }
    .group-data-\[collapsible\=offcanvas\]\:translate-x-0:is(:where(.group)[data-collapsible=offcanvas] *) { --tw-translate-x:calc(var(--spacing)*0); translate:var(--tw-translate-x)var(--tw-translate-y) }
    .group-data-\[disabled\=true\]\:pointer-events-none:is(:where(.group)[data-disabled=true] *) { pointer-events:none }
    .group-data-\[disabled\=true\]\:opacity-50:is(:where(.group)[data-disabled=true] *) { opacity:.5 }
    .group-data-\[side\=left\]\:-right-4:is(:where(.group)[data-side=left] *) { right:calc(var(--spacing)*-4) }
    .group-data-\[side\=left\]\:border-r:is(:where(.group)[data-side=left] *) { border-right-style:var(--tw-border-style); border-right-width:1px }
    .group-data-\[side\=right\]\:left-0:is(:where(.group)[data-side=right] *) { left:calc(var(--spacing)*0) }
    .group-data-\[side\=right\]\:rotate-180:is(:where(.group)[data-side=right] *) { rotate:180deg }
    .group-data-\[side\=right\]\:border-l:is(:where(.group)[data-side=right] *) { border-left-style:var(--tw-border-style); border-left-width:1px }
    .group-data-\[variant\=floating\]\:rounded-lg:is(:where(.group)[data-variant=floating] *) { border-radius:var(--radius) }
    .group-data-\[variant\=floating\]\:border:is(:where(.group)[data-variant=floating] *) { border-style:var(--tw-border-style); border-width:1px }
    .group-data-\[variant\=floating\]\:border-sidebar-border:is(:where(.group)[data-variant=floating] *) { border-color:var(--sidebar-border) }
    .group-data-\[variant\=floating\]\:shadow-sm:is(:where(.group)[data-variant=floating] *) { --tw-shadow:0 1px 3px 0 var(--tw-shadow-color,#0000001a),0 1px 2px -1px var(--tw-shadow-color,#0000001a); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) }
    .group-data-\[vaul-drawer-direction\=bottom\]\/drawer-content\:block:is(:where(.group\/drawer-content)[data-vaul-drawer-direction=bottom] *) { display:block }
    @media (hover:hover) { .peer-hover\/menu-button\:text-sidebar-accent-foreground:is(:where(.peer\/menu-button):hover~*) { color:var(--sidebar-accent-foreground) } }
    .peer-disabled\:cursor-not-allowed:is(:where(.peer):disabled~*) { cursor:not-allowed }
    .peer-disabled\:opacity-50:is(:where(.peer):disabled~*) { opacity:.5 }
    .peer-data-\[active\=true\]\/menu-button\:text-sidebar-accent-foreground:is(:where(.peer\/menu-button)[data-active=true]~*) { color:var(--sidebar-accent-foreground) }
    .peer-data-\[size\=default\]\/menu-button\:top-1\.5:is(:where(.peer\/menu-button)[data-size=default]~*) { top:calc(var(--spacing)*1.5) }
    .peer-data-\[size\=lg\]\/menu-button\:top-2\.5:is(:where(.peer\/menu-button)[data-size=lg]~*) { top:calc(var(--spacing)*2.5) }
    .peer-data-\[size\=sm\]\/menu-button\:top-1:is(:where(.peer\/menu-button)[data-size=sm]~*) { top:calc(var(--spacing)*1) }
    .selection\:bg-primary ::selection { background-color:var(--primary) }
    .selection\:bg-primary::selection { background-color:var(--primary) }
    .selection\:text-primary-foreground ::selection { color:var(--primary-foreground) }
    .selection\:text-primary-foreground::selection { color:var(--primary-foreground) }
    .file\:inline-flex::file-selector-button { display:inline-flex }
    .file\:h-7::file-selector-button { height:calc(var(--spacing)*7) }
    .file\:border-0::file-selector-button { border-style:var(--tw-border-style); border-width:0 }
    .file\:bg-transparent::file-selector-button { background-color:#0000 }
    .file\:text-sm::file-selector-button { font-size:var(--text-sm); line-height:var(--tw-leading,var(--text-sm--line-height)) }
    .file\:font-medium::file-selector-button { --tw-font-weight:var(--font-weight-medium); font-weight:var(--font-weight-medium) }
    .file\:text-foreground::file-selector-button { color:var(--foreground) }
    .placeholder\:text-muted-foreground::placeholder { color:var(--muted-foreground) }
    .after\:absolute:after { content:var(--tw-content); position:absolute }
    .after\:-inset-2:after { content:var(--tw-content); inset:calc(var(--spacing)*-2) }
    .after\:inset-y-0:after { content:var(--tw-content); inset-block:calc(var(--spacing)*0) }
    .after\:left-1\/2:after { content:var(--tw-content); left:50% }
    .after\:w-\[2px\]:after { content:var(--tw-content); width:2px }
    .group-data-\[collapsible\=offcanvas\]\:after\:left-full:is(:where(.group)[data-collapsible=offcanvas] *):after { content:var(--tw-content); left:100% }
    .first\:rounded-l-md:first-child { border-top-left-radius:calc(var(--radius) - 2px); border-bottom-left-radius:calc(var(--radius) - 2px) }
    .last\:rounded-r-md:last-child { border-top-right-radius:calc(var(--radius) - 2px); border-bottom-right-radius:calc(var(--radius) - 2px) }
    @media (hover:hover) { .hover\:bg-accent:hover, .hover\:bg-accent\/50:hover { background-color:var(--accent) } @supports (color:color-mix(in lab,red,red)) { .hover\:bg-accent\/50:hover { background-color:color-mix(in oklab,var(--accent)50%,transparent) } } .hover\:bg-destructive\/90:hover { background-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .hover\:bg-destructive\/90:hover { background-color:color-mix(in oklab,var(--destructive)90%,transparent) } } .hover\:bg-input\/30:hover { background-color:var(--input) } @supports (color:color-mix(in lab,red,red)) { .hover\:bg-input\/30:hover { background-color:color-mix(in oklab,var(--input)30%,transparent) } } .hover\:bg-muted:hover, .hover\:bg-muted\/50:hover { background-color:var(--muted) } @supports (color:color-mix(in lab,red,red)) { .hover\:bg-muted\/50:hover { background-color:color-mix(in oklab,var(--muted)50%,transparent) } } .hover\:bg-primary\/90:hover { background-color:var(--primary) } @supports (color:color-mix(in lab,red,red)) { .hover\:bg-primary\/90:hover { background-color:color-mix(in oklab,var(--primary)90%,transparent) } } .hover\:bg-secondary\/80:hover { background-color:var(--secondary) } @supports (color:color-mix(in lab,red,red)) { .hover\:bg-secondary\/80:hover { background-color:color-mix(in oklab,var(--secondary)80%,transparent) } } .hover\:bg-sidebar-accent:hover { background-color:var(--sidebar-accent) } .hover\:bg-transparent:hover { background-color:#0000 } .hover\:text-accent-foreground:hover { color:var(--accent-foreground) } .hover\:text-foreground:hover { color:var(--foreground) } .hover\:text-muted-foreground:hover { color:var(--muted-foreground) } .hover\:text-primary:hover { color:var(--primary) } .hover\:text-primary-foreground:hover { color:var(--primary-foreground) } .hover\:text-sidebar-accent-foreground:hover { color:var(--sidebar-accent-foreground) } .hover\:underline:hover { text-decoration-line:underline } .hover\:opacity-100:hover { opacity:1 } .hover\:shadow-\[0_0_0_1px_hsl\(var\(--sidebar-accent\)\)\]:hover { --tw-shadow:0 0 0 1px var(--tw-shadow-color,hsl(var(--sidebar-accent))); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) } .hover\:group-data-\[collapsible\=offcanvas\]\:bg-sidebar:hover:is(:where(.group)[data-collapsible=offcanvas] *) { background-color:var(--sidebar) } .hover\:after\:bg-sidebar-border:hover:after { content:var(--tw-content); background-color:var(--sidebar-border) } }
    .focus\:z-10:focus { z-index:10 } .focus\:bg-accent:focus { background-color:var(--accent) } .focus\:text-accent-foreground:focus { color:var(--accent-foreground) } .focus\:ring-2:focus { --tw-ring-shadow:var(--tw-ring-inset,)0 0 0 calc(2px + var(--tw-ring-offset-width))var(--tw-ring-color,currentcolor); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) } .focus\:ring-ring:focus { --tw-ring-color:var(--ring) } .focus\:ring-offset-2:focus { --tw-ring-offset-width:2px; --tw-ring-offset-shadow:var(--tw-ring-inset,)0 0 0 var(--tw-ring-offset-width)var(--tw-ring-offset-color) } .focus\:outline-hidden:focus { --tw-outline-style:none; outline-style:none } @media (forced-colors:active) { .focus\:outline-hidden:focus { outline-offset:2px; outline:2px solid #0000 } }
    .focus-visible\:z-10:focus-visible { z-index:10 } .focus-visible\:border:focus-visible { border-style:var(--tw-border-style); border-width:1px } .focus-visible\:border-ring:focus-visible { border-color:var(--ring) } .focus-visible\:bg-background:focus-visible { background-color:var(--background) } .focus-visible\:ring-1:focus-visible { --tw-ring-shadow:var(--tw-ring-inset,)0 0 0 calc(1px + var(--tw-ring-offset-width))var(--tw-ring-color,currentcolor); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) } .focus-visible\:ring-2:focus-visible { --tw-ring-shadow:var(--tw-ring-inset,)0 0 0 calc(2px + var(--tw-ring-offset-width))var(--tw-ring-color,currentcolor); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) } .focus-visible\:ring-\[3px\]:focus-visible { --tw-ring-shadow:var(--tw-ring-inset,)0 0 0 calc(3px + var(--tw-ring-offset-width))var(--tw-ring-color,currentcolor); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) } .focus-visible\:ring-destructive\/20:focus-visible { --tw-ring-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .focus-visible\:ring-destructive\/20:focus-visible { --tw-ring-color:color-mix(in oklab,var(--destructive)20%,transparent) } } .focus-visible\:ring-ring:focus-visible, .focus-visible\:ring-ring\/50:focus-visible { --tw-ring-color:var(--ring) } @supports (color:color-mix(in lab,red,red)) { .focus-visible\:ring-ring\/50:focus-visible { --tw-ring-color:color-mix(in oklab,var(--ring)50%,transparent) } } .focus-visible\:ring-offset-2:focus-visible { --tw-ring-offset-width:2px; --tw-ring-offset-shadow:var(--tw-ring-inset,)0 0 0 var(--tw-ring-offset-width)var(--tw-ring-offset-color) } .focus-visible\:ring-offset-background:focus-visible { --tw-ring-offset-color:var(--background) } .focus-visible\:outline-1:focus-visible { outline-style:var(--tw-outline-style); outline-width:1px } .focus-visible\:outline-ring:focus-visible { outline-color:var(--ring) }
    .active\:bg-primary\/90:active { background-color:var(--primary) } @supports (color:color-mix(in lab,red,red)) { .active\:bg-primary\/90:active { background-color:color-mix(in oklab,var(--primary)90%,transparent) } } .active\:bg-sidebar-accent:active { background-color:var(--sidebar-accent) } .active\:text-primary-foreground:active { color:var(--primary-foreground) } .active\:text-sidebar-accent-foreground:active { color:var(--sidebar-accent-foreground) }
    .disabled\:pointer-events-none:disabled { pointer-events:none } .disabled\:cursor-not-allowed:disabled { cursor:not-allowed } .disabled\:opacity-50:disabled { opacity:.5 }
    :where([data-side=left]) .in-data-\[side\=left\]\:cursor-w-resize { cursor:w-resize } :where([data-side=right]) .in-data-\[side\=right\]\:cursor-e-resize { cursor:e-resize }
    .has-data-\[slot\=card-action\]\:grid-cols-\[1fr_auto\]:has([data-slot=card-action]) { grid-template-columns:1fr auto } .has-data-\[variant\=inset\]\:bg-sidebar:has([data-variant=inset]) { background-color:var(--sidebar) } .has-\[\>svg\]\:px-2\.5:has(>svg) { padding-inline:calc(var(--spacing)*2.5) } .has-\[\>svg\]\:px-3:has(>svg) { padding-inline:calc(var(--spacing)*3) } .has-\[\>svg\]\:px-4:has(>svg) { padding-inline:calc(var(--spacing)*4) }
    .aria-disabled\:pointer-events-none[aria-disabled=true] { pointer-events:none } .aria-disabled\:opacity-50[aria-disabled=true] { opacity:.5 } .aria-invalid\:border-destructive[aria-invalid=true] { border-color:var(--destructive) } .aria-invalid\:ring-destructive\/20[aria-invalid=true] { --tw-ring-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .aria-invalid\:ring-destructive\/20[aria-invalid=true] { --tw-ring-color:color-mix(in oklab,var(--destructive)20%,transparent) } }
    .data-\[active\=true\]\:bg-sidebar-accent[data-active=true] { background-color:var(--sidebar-accent) } .data-\[active\=true\]\:font-medium[data-active=true] { --tw-font-weight:var(--font-weight-medium); font-weight:var(--font-weight-medium) } .data-\[active\=true\]\:text-sidebar-accent-foreground[data-active=true] { color:var(--sidebar-accent-foreground) }
    .data-\[disabled\]\:pointer-events-none[data-disabled] { pointer-events:none } .data-\[disabled\]\:opacity-50[data-disabled] { opacity:.5 }
    .data-\[dragging\=true\]\:z-10[data-dragging=true] { z-index:10 } .data-\[dragging\=true\]\:opacity-80[data-dragging=true] { opacity:.8 }
    .data-\[inset\]\:pl-8[data-inset] { padding-left:calc(var(--spacing)*8) }
    .data-\[orientation\=horizontal\]\:h-px[data-orientation=horizontal] { height:1px } .data-\[orientation\=horizontal\]\:w-full[data-orientation=horizontal] { width:100% }
    .data-\[orientation\=vertical\]\:h-full[data-orientation=vertical] { height:100% } .data-\[orientation\=vertical\]\:w-px[data-orientation=vertical] { width:1px }
    .data-\[placeholder\]\:text-muted-foreground[data-placeholder] { color:var(--muted-foreground) }
    .data-\[side\=bottom\]\:translate-y-1[data-side=bottom] { --tw-translate-y:calc(var(--spacing)*1); translate:var(--tw-translate-x)var(--tw-translate-y) } .data-\[side\=bottom\]\:slide-in-from-top-2[data-side=bottom] { --tw-enter-translate-y:calc(2*var(--spacing)*-1) }
    .data-\[side\=left\]\:-translate-x-1[data-side=left] { --tw-translate-x:calc(var(--spacing)*-1); translate:var(--tw-translate-x)var(--tw-translate-y) } .data-\[side\=left\]\:slide-in-from-right-2[data-side=left] { --tw-enter-translate-x:calc(2*var(--spacing)) }
    .data-\[side\=right\]\:translate-x-1[data-side=right] { --tw-translate-x:calc(var(--spacing)*1); translate:var(--tw-translate-x)var(--tw-translate-y) } .data-\[side\=right\]\:slide-in-from-left-2[data-side=right] { --tw-enter-translate-x:calc(2*var(--spacing)*-1) }
    .data-\[side\=top\]\:-translate-y-1[data-side=top] { --tw-translate-y:calc(var(--spacing)*-1); translate:var(--tw-translate-x)var(--tw-translate-y) } .data-\[side\=top\]\:slide-in-from-bottom-2[data-side=top] { --tw-enter-translate-y:calc(2*var(--spacing)) }
    .data-\[size\=default\]\:h-9[data-size=default] { height:calc(var(--spacing)*9) } .data-\[size\=sm\]\:h-8[data-size=sm] { height:calc(var(--spacing)*8) }
    :is(.\*\*\:data-\[slot\=badge\]\:size-5 *)[data-slot=badge] { width:calc(var(--spacing)*5); height:calc(var(--spacing)*5) } :is(.\*\*\:data-\[slot\=badge\]\:rounded-full *)[data-slot=badge] { border-radius:3.40282e+38px } :is(.\*\*\:data-\[slot\=badge\]\:bg-muted-foreground\/30 *)[data-slot=badge] { background-color:var(--muted-foreground) } @supports (color:color-mix(in lab,red,red)) { :is(.\*\*\:data-\[slot\=badge\]\:bg-muted-foreground\/30 *)[data-slot=badge] { background-color:color-mix(in oklab,var(--muted-foreground)30%,transparent) } } :is(.\*\*\:data-\[slot\=badge\]\:px-1 *)[data-slot=badge] { padding-inline:calc(var(--spacing)*1) }
    :is(.\*\:data-\[slot\=card\]\:bg-gradient-to-t>*)[data-slot=card] { --tw-gradient-position:to top in oklab; background-image:linear-gradient(var(--tw-gradient-stops)) } :is(.\*\:data-\[slot\=card\]\:from-primary\/5>*)[data-slot=card] { --tw-gradient-from:var(--primary); --tw-gradient-stops:var(--tw-gradient-via-stops,var(--tw-gradient-position),var(--tw-gradient-from)var(--tw-gradient-from-position),var(--tw-gradient-to)var(--tw-gradient-to-position)) } @supports (color:color-mix(in lab,red,red)) { :is(.\*\:data-\[slot\=card\]\:from-primary\/5>*)[data-slot=card] { --tw-gradient-from:color-mix(in oklab,var(--primary)5%,transparent) } } :is(.\*\:data-\[slot\=card\]\:to-card>*)[data-slot=card] { --tw-gradient-to:var(--card); --tw-gradient-stops:var(--tw-gradient-via-stops,var(--tw-gradient-position),var(--tw-gradient-from)var(--tw-gradient-from-position),var(--tw-gradient-to)var(--tw-gradient-to-position)) } :is(.\*\:data-\[slot\=card\]\:shadow-xs>*)[data-slot=card] { --tw-shadow:0 1px 2px 0 var(--tw-shadow-color,#0000000d); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) }
    :is(.\*\:data-\[slot\=select-value\]\:line-clamp-1>*)[data-slot=select-value] { -webkit-line-clamp:1; -webkit-box-orient:vertical; display:-webkit-box; overflow:hidden } :is(.\*\:data-\[slot\=select-value\]\:flex>*)[data-slot=select-value] { display:flex } :is(.\*\:data-\[slot\=select-value\]\:items-center>*)[data-slot=select-value] { align-items:center } :is(.\*\:data-\[slot\=select-value\]\:gap-2>*)[data-slot=select-value] { gap:calc(var(--spacing)*2) } :is(.\*\*\:data-\[slot\=select-value\]\:block *)[data-slot=select-value] { display:block } :is(.\*\*\:data-\[slot\=select-value\]\:truncate *)[data-slot=select-value] { text-overflow:ellipsis; white-space:nowrap; overflow:hidden }
    .data-\[slot\=sidebar-menu-button\]\:\!p-1\.5[data-slot=sidebar-menu-button] { padding:calc(var(--spacing)*1.5)!important }
    :is(.\*\*\:data-\[slot\=table-cell\]\:first\:w-8 *)[data-slot=table-cell]:first-child { width:calc(var(--spacing)*8) }
    :is(.\*\:data-\[slot\=toggle-group-item\]\:\!px-4>*)[data-slot=toggle-group-item] { padding-inline:calc(var(--spacing)*4)!important }
    .data-\[state\=active\]\:bg-background[data-state=active] { background-color:var(--background) } .data-\[state\=active\]\:shadow-sm[data-state=active] { --tw-shadow:0 1px 3px 0 var(--tw-shadow-color,#0000001a),0 1px 2px -1px var(--tw-shadow-color,#0000001a); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) }
    .data-\[state\=checked\]\:border-primary[data-state=checked] { border-color:var(--primary) } .data-\[state\=checked\]\:bg-primary[data-state=checked] { background-color:var(--primary) } .data-\[state\=checked\]\:text-primary-foreground[data-state=checked] { color:var(--primary-foreground) }
    .data-\[state\=closed\]\:animate-out[data-state=closed] { animation:exit var(--tw-duration,.15s)var(--tw-ease,ease) } .data-\[state\=closed\]\:duration-300[data-state=closed] { --tw-duration:.3s; transition-duration:.3s } .data-\[state\=closed\]\:fade-out-0[data-state=closed] { --tw-exit-opacity:0 } .data-\[state\=closed\]\:slide-out-to-bottom[data-state=closed] { --tw-exit-translate-y:100% } .data-\[state\=closed\]\:slide-out-to-left[data-state=closed] { --tw-exit-translate-x:-100% } .data-\[state\=closed\]\:slide-out-to-right[data-state=closed] { --tw-exit-translate-x:100% } .data-\[state\=closed\]\:slide-out-to-top[data-state=closed] { --tw-exit-translate-y:-100% } .data-\[state\=closed\]\:zoom-out-95[data-state=closed] { --tw-exit-scale:.95 }
    .data-\[state\=on\]\:bg-accent[data-state=on] { background-color:var(--accent) } .data-\[state\=on\]\:text-accent-foreground[data-state=on] { color:var(--accent-foreground) }
    .data-\[state\=open\]\:animate-in[data-state=open] { animation:enter var(--tw-duration,.15s)var(--tw-ease,ease) } .data-\[state\=open\]\:bg-accent[data-state=open] { background-color:var(--accent) } .data-\[state\=open\]\:bg-muted[data-state=open] { background-color:var(--muted) } .data-\[state\=open\]\:bg-secondary[data-state=open] { background-color:var(--secondary) } .data-\[state\=open\]\:text-accent-foreground[data-state=open] { color:var(--accent-foreground) } .data-\[state\=open\]\:opacity-100[data-state=open] { opacity:1 } .data-\[state\=open\]\:duration-500[data-state=open] { --tw-duration:.5s; transition-duration:.5s } .data-\[state\=open\]\:fade-in-0[data-state=open] { --tw-enter-opacity:0 } .data-\[state\=open\]\:slide-in-from-bottom[data-state=open] { --tw-enter-translate-y:100% } .data-\[state\=open\]\:slide-in-from-left[data-state=left] { --tw-enter-translate-x:-100% } .data-\[state\=open\]\:slide-in-from-right[data-state=right] { --tw-enter-translate-x:100% } .data-\[state\=open\]\:slide-in-from-top[data-state=top] { --tw-enter-translate-y:-100% } .data-\[state\=open\]\:zoom-in-95[data-state=open] { --tw-enter-scale:.95 }
    @media (hover:hover) { .data-\[state\=open\]\:hover\:bg-sidebar-accent[data-state=open]:hover { background-color:var(--sidebar-accent) } .data-\[state\=open\]\:hover\:text-sidebar-accent-foreground[data-state=open]:hover { color:var(--sidebar-accent-foreground) } }
    .data-\[state\=selected\]\:bg-muted[data-state=selected] { background-color:var(--muted) }
    .data-\[variant\=destructive\]\:text-destructive[data-variant=destructive] { color:var(--destructive) } .data-\[variant\=destructive\]\:focus\:bg-destructive\/10[data-variant=destructive]:focus { background-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .data-\[variant\=destructive\]\:focus\:bg-destructive\/10[data-variant=destructive]:focus { background-color:color-mix(in oklab,var(--destructive)10%,transparent) } } .data-\[variant\=destructive\]\:focus\:text-destructive[data-variant=destructive]:focus { color:var(--destructive) }
    .data-\[variant\=outline\]\:border-l-0[data-variant=outline] { border-left-style:var(--tw-border-style); border-left-width:0 } .data-\[variant\=outline\]\:shadow-xs[data-variant=outline] { --tw-shadow:0 1px 2px 0 var(--tw-shadow-color,#0000000d); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) } .data-\[variant\=outline\]\:first\:border-l[data-variant=outline]:first-child { border-left-style:var(--tw-border-style); border-left-width:1px }
    .data-\[vaul-drawer-direction\=bottom\]\:inset-x-0[data-vaul-drawer-direction=bottom] { inset-inline:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=bottom\]\:bottom-0[data-vaul-drawer-direction=bottom] { bottom:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=bottom\]\:mt-24[data-vaul-drawer-direction=bottom] { margin-top:calc(var(--spacing)*24) } .data-\[vaul-drawer-direction\=bottom\]\:max-h-\[80vh\][data-vaul-drawer-direction=bottom] { max-height:80vh } .data-\[vaul-drawer-direction\=bottom\]\:rounded-t-lg[data-vaul-drawer-direction=bottom] { border-top-left-radius:var(--radius); border-top-right-radius:var(--radius) } .data-\[vaul-drawer-direction\=bottom\]\:border-t[data-vaul-drawer-direction=bottom] { border-top-style:var(--tw-border-style); border-top-width:1px }
    .data-\[vaul-drawer-direction\=left\]\:inset-y-0[data-vaul-drawer-direction=left] { inset-block:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=left\]\:left-0[data-vaul-drawer-direction=left] { left:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=left\]\:w-3\/4[data-vaul-drawer-direction=left] { width:75% } .data-\[vaul-drawer-direction\=left\]\:border-r[data-vaul-drawer-direction=left] { border-right-style:var(--tw-border-style); border-right-width:1px }
    .data-\[vaul-drawer-direction\=right\]\:inset-y-0[data-vaul-drawer-direction=right] { inset-block:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=right\]\:right-0[data-vaul-drawer-direction=right] { right:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=right\]\:w-3\/4[data-vaul-drawer-direction=right] { width:75% } .data-\[vaul-drawer-direction\=right\]\:border-l[data-vaul-drawer-direction=right] { border-left-style:var(--tw-border-style); border-left-width:1px }
    .data-\[vaul-drawer-direction\=top\]\:inset-x-0[data-vaul-drawer-direction=top] { inset-inline:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=top\]\:top-0[data-vaul-drawer-direction=top] { top:calc(var(--spacing)*0) } .data-\[vaul-drawer-direction\=top\]\:mb-24[data-vaul-drawer-direction=top] { margin-bottom:calc(var(--spacing)*24) } .data-\[vaul-drawer-direction\=top\]\:max-h-\[80vh\][data-vaul-drawer-direction=top] { max-height:80vh } .data-\[vaul-drawer-direction\=top\]\:rounded-b-lg[data-vaul-drawer-direction=top] { border-bottom-right-radius:var(--radius); border-bottom-left-radius:var(--radius) } .data-\[vaul-drawer-direction\=top\]\:border-b[data-vaul-drawer-direction=top] { border-bottom-style:var(--tw-border-style); border-bottom-width:1px }
    @supports ((-webkit-backdrop-filter:var(--tw )) or (backdrop-filter:var(--tw ))) { .supports-\[backdrop-filter\]\:bg-background\/75 { background-color:var(--background) } @supports (color:color-mix(in lab,red,red)) { .supports-\[backdrop-filter\]\:bg-background\/75 { background-color:color-mix(in oklab,var(--background)75%,transparent) } } }
    @media (min-width:40rem) { .sm\:flex { display:flex } .sm\:max-w-sm { max-width:var(--container-sm) } .sm\:gap-2\.5 { gap:calc(var(--spacing)*2.5) } .sm\:gap-x-4 { column-gap:calc(var(--spacing)*4) } .sm\:px-6 { padding-inline:calc(var(--spacing)*6) } .sm\:pt-6 { padding-top:calc(var(--spacing)*6) } .data-\[vaul-drawer-direction\=left\]\:sm\:max-w-sm[data-vaul-drawer-direction=left], .data-\[vaul-drawer-direction\=right\]\:sm\:max-w-sm[data-vaul-drawer-direction=right] { max-width:var(--container-sm) } }
    @media (min-width:48rem) { .md\:block { display:block } .md\:flex { display:flex } .md\:grid { display:grid } .md\:inline-flex { display:inline-flex } .md\:gap-2 { gap:calc(var(--spacing)*2) } .md\:gap-6 { gap:calc(var(--spacing)*6) } .md\:p-2 { padding:calc(var(--spacing)*2) } .md\:p-6 { padding:calc(var(--spacing)*6) } .md\:px-4 { padding-inline:calc(var(--spacing)*4) } .md\:py-6 { padding-block:calc(var(--spacing)*6) } .md\:py-12 { padding-block:calc(var(--spacing)*12) } .md\:pt-6 { padding-top:calc(var(--spacing)*6) } .md\:pb-3 { padding-bottom:calc(var(--spacing)*3) } .md\:text-sm { font-size:var(--text-sm); line-height:var(--tw-leading,var(--text-sm--line-height)) } .md\:opacity-0 { opacity:0 } .md\:peer-data-\[variant\=inset\]\:m-2:is(:where(.peer)[data-variant=inset]~*) { margin:calc(var(--spacing)*2) } .md\:peer-data-\[variant\=inset\]\:ml-0:is(:where(.peer)[data-variant=inset]~*) { margin-left:calc(var(--spacing)*0) } .md\:peer-data-\[variant\=inset\]\:rounded-xl:is(:where(.peer)[data-variant=inset]~*) { border-radius:calc(var(--radius) + 4px) } .md\:peer-data-\[variant\=inset\]\:shadow-sm:is(:where(.peer)[data-variant=inset]~*) { --tw-shadow:0 1px 3px 0 var(--tw-shadow-color,#0000001a),0 1px 2px -1px var(--tw-shadow-color,#0000001a); box-shadow:var(--tw-inset-shadow),var(--tw-inset-ring-shadow),var(--tw-ring-offset-shadow),var(--tw-ring-shadow),var(--tw-shadow) } .md\:peer-data-\[variant\=inset\]\:peer-data-\[state\=collapsed\]\:ml-2:is(:where(.peer)[data-variant=inset]~*):is(:where(.peer)[data-state=collapsed]~*) { margin-left:calc(var(--spacing)*2) } .md\:after\:hidden:after { content:var(--tw-content); display:none } }
    @media (min-width:64rem) { .lg\:ml-0 { margin-left:calc(var(--spacing)*0) } .lg\:flex { display:flex } .lg\:hidden { display:none } .lg\:inline { display:inline } .lg\:w-fit { width:fit-content } .lg\:grid-cols-4 { grid-template-columns:repeat(4,minmax(0,1fr)) } .lg\:px-6 { padding-inline:calc(var(--spacing)*6) } }
    @container card (min-width:250px) { .\[\@250px\]\/card\:text-3xl { font-size:var(--text-3xl); line-height:var(--tw-leading,var(--text-3xl--line-height)) } }
    @container card (min-width:540px) { .\[\@540px\]\/card\:block { display:block } .\[\@540px\]\/card\:hidden { display:none } }
    @container card (min-width:767px) { .\[\@767px\]\/card\:flex { display:flex } .\[\@767px\]\/card\:hidden { display:none } }
    @container main (min-width:56rem) { .\[\@4xl\]\/main\:flex { display:flex } .\[\@4xl\]\/main\:hidden { display:none } }
    .dark\:border-input:is(.dark *) { border-color:var(--input) }
    .dark\:bg-destructive\/60:is(.dark *) { background-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .dark\:bg-destructive\/60:is(.dark *) { background-color:color-mix(in oklab,var(--destructive)60%,transparent) } } .dark\:bg-input\/30:is(.dark *) { background-color:var(--input) } @supports (color:color-mix(in lab,red,red)) { .dark\:bg-input\/30:is(.dark *) { background-color:color-mix(in oklab,var(--input)30%,transparent) } } .dark\:bg-transparent:is(.dark *) { background-color:#0000 }
    .dark\:fill-green-400:is(.dark *) { fill:var(--color-green-400) } .dark\:text-muted-foreground:is(.dark *) { color:var(--muted-foreground) }
    @media (hover:hover) { .dark\:hover\:bg-accent\/50:is(.dark *):hover { background-color:var(--accent) } @supports (color:color-mix(in lab,red,red)) { .dark\:hover\:bg-accent\/50:is(.dark *):hover { background-color:color-mix(in oklab,var(--accent)50%,transparent) } } .dark\:hover\:bg-input\/30:is(.dark *):hover { background-color:var(--input) } @supports (color:color-mix(in lab,red,red)) { .dark\:hover\:bg-input\/30:is(.dark *):hover { background-color:color-mix(in oklab,var(--input)30%,transparent) } } .dark\:hover\:bg-input\/50:is(.dark *):hover { background-color:var(--input) } @supports (color:color-mix(in lab,red,red)) { .dark\:hover\:bg-input\/50:is(.dark *):hover { background-color:color-mix(in oklab,var(--input)50%,transparent) } } }
    .dark\:focus-visible\:bg-input\/30:is(.dark *):focus-visible { background-color:var(--input) } @supports (color:color-mix(in lab,red,red)) { .dark\:focus-visible\:bg-input\/30:is(.dark *):focus-visible { background-color:color-mix(in oklab,var(--input)30%,transparent) } } .dark\:focus-visible\:ring-destructive\/40:is(.dark *):focus-visible { --tw-ring-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .dark\:focus-visible\:ring-destructive\/40:is(.dark *):focus-visible { --tw-ring-color:color-mix(in oklab,var(--destructive)40%,transparent) } } .dark\:aria-invalid\:ring-destructive\/40:is(.dark *)[aria-invalid=true] { --tw-ring-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .dark\:aria-invalid\:ring-destructive\/40:is(.dark *)[aria-invalid=true] { --tw-ring-color:color-mix(in oklab,var(--destructive)40%,transparent) } }
    :is(.dark\:\*\:data-\[slot\=card\]\:bg-card:is(.dark *)>*)[data-slot=card] { background-color:var(--card) }
    .dark\:data-\[state\=active\]\:border-input:is(.dark *)[data-state=active] { border-color:var(--input) } .dark\:data-\[state\=active\]\:bg-input\/30:is(.dark *)[data-state=active] { background-color:var(--input) } @supports (color:color-mix(in lab,red,red)) { .dark\:data-\[state\=active\]\:bg-input\/30:is(.dark *)[data-state=active] { background-color:color-mix(in oklab,var(--input)30%,transparent) } } .dark\:data-\[state\=active\]\:text-foreground:is(.dark *)[data-state=active] { color:var(--foreground) }
    .dark\:data-\[state\=checked\]\:bg-primary:is(.dark *)[data-state=checked] { background-color:var(--primary) }
    .dark\:data-\[variant\=destructive\]\:focus\:bg-destructive\/20:is(.dark *)[data-variant=destructive]:focus { background-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { .dark\:data-\[variant\=destructive\]\:focus\:bg-destructive\/20:is(.dark *)[data-variant=destructive]:focus { background-color:color-mix(in oklab,var(--destructive)20%,transparent) } }
    .\[\&_\.recharts-cartesian-axis-tick_text\]\:fill-muted-foreground .recharts-cartesian-axis-tick text { fill:var(--muted-foreground) } .\[\&_\.recharts-cartesian-grid_line\[stroke\=\'\#ccc\'\]\]\:stroke-border\/50 .recharts-cartesian-grid line[stroke=\#ccc] { stroke:var(--border) } @supports (color:color-mix(in lab,red,red)) { .\[\&_\.recharts-cartesian-grid_line\[stroke\=\'\#ccc\'\]\]\:stroke-border\/50 .recharts-cartesian-grid line[stroke=\#ccc] { stroke:color-mix(in oklab,var(--border)50%,transparent) } } .\[\&_\.recharts-curve\.recharts-tooltip-cursor\]\:stroke-border .recharts-curve.recharts-tooltip-cursor { stroke:var(--border) } .\[\&_\.recharts-dot\[stroke\=\'\#fff\'\]\]\:stroke-transparent .recharts-dot[stroke=\#fff] { stroke:#0000 } .\[\&_\.recharts-layer\]\:outline-hidden .recharts-layer { --tw-outline-style:none; outline-style:none } @media (forced-colors:active) { .\[\&_\.recharts-layer\]\:outline-hidden .recharts-layer { outline-offset:2px; outline:2px solid #0000 } } .\[\&_\.recharts-polar-grid_\[stroke\=\'\#ccc\'\]\]\:stroke-border .recharts-polar-grid [stroke=\#ccc] { stroke:var(--border) } .\[\&_\.recharts-radial-bar-background-sector\]\:fill-muted .recharts-radial-bar-background-sector, .\[\&_\.recharts-rectangle\.recharts-tooltip-cursor\]\:fill-muted .recharts-rectangle.recharts-tooltip-cursor { fill:var(--muted) } .\[\&_\.recharts-reference-line_\[stroke\=\'\#ccc\'\]\]\:stroke-border .recharts-reference-line [stroke=\#ccc] { stroke:var(--border) } .\[\&_\.recharts-sector\]\:outline-hidden .recharts-sector { --tw-outline-style:none; outline-style:none } @media (forced-colors:active) { .\[\&_\.recharts-sector\]\:outline-hidden .recharts-sector { outline-offset:2px; outline:2px solid #0000 } } .\[\&_\.recharts-sector\[stroke\=\'\#fff\'\]\]\:stroke-transparent .recharts-sector[stroke=\#fff] { stroke:#0000 } .\[\&_\.recharts-surface\]\:outline-hidden .recharts-surface { --tw-outline-style:none; outline-style:none } @media (forced-colors:active) { .\[\&_\.recharts-surface\]\:outline-hidden .recharts-surface { outline-offset:2px; outline:2px solid #0000 } }
    .\[\&_svg\]\:pointer-events-none svg { pointer-events:none } .\[\&_svg\]\:shrink-0 svg { flex-shrink:0 } .\[\&_svg\:not\(\[class\*\=\'size-\'\]\)\]\:size-4 svg:not([class*=size-]) { width:calc(var(--spacing)*4); height:calc(var(--spacing)*4) } .\[\&_svg\:not\(\[class\*\=\'text-\'\]\)\]\:text-muted-foreground svg:not([class*=text-]) { color:var(--muted-foreground) } .\[\&_tr\]\:border-b tr { border-bottom-style:var(--tw-border-style); border-bottom-width:1px } .\[\&_tr\:last-child\]\:border-0 tr:last-child { border-style:var(--tw-border-style); border-width:0 } .\[\&\:has\(\[role\=checkbox\]\)\]\:pr-0:has([role=checkbox]) { padding-right:calc(var(--spacing)*0) } .\[\.border-b\]\:pb-6.border-b { padding-bottom:calc(var(--spacing)*6) } .\[\.border-t\]\:pt-6.border-t { padding-top:calc(var(--spacing)*6) }
    :is(.\*\:\[span\]\:last\:flex>*):is(span):last-child { display:flex } :is(.\*\:\[span\]\:last\:items-center>*):is(span):last-child { align-items:center } :is(.\*\:\[span\]\:last\:gap-2>*):is(span):last-child { gap:calc(var(--spacing)*2) }
    :is(.data-\[variant\=destructive\]\:\*\:\[svg\]\:\!text-destructive[data-variant=destructive]>*):is(svg) { color:var(--destructive)!important }
    .\[\&\>\[role\=checkbox\]\]\:translate-y-\[2px\]>[role=checkbox] { --tw-translate-y:2px; translate:var(--tw-translate-x)var(--tw-translate-y) } .\[\&\>button\]\:hidden>button { display:none } .\[\&\>span\:last-child\]\:truncate>span:last-child { text-overflow:ellipsis; white-space:nowrap; overflow:hidden } .\[\&\>svg\]\:pointer-events-none>svg { pointer-events:none } .\[\&\>svg\]\:size-3>svg { width:calc(var(--spacing)*3); height:calc(var(--spacing)*3) } .\[\&\>svg\]\:size-3\.5>svg { width:calc(var(--spacing)*3.5); height:calc(var(--spacing)*3.5) } .\[\&\>svg\]\:size-4>svg { width:calc(var(--spacing)*4); height:calc(var(--spacing)*4) } .\[\&\>svg\]\:h-2\.5>svg { height:calc(var(--spacing)*2.5) } .\[\&\>svg\]\:h-3>svg { height:calc(var(--spacing)*3) } .\[\&\>svg\]\:w-2\.5>svg { width:calc(var(--spacing)*2.5) } .\[\&\>svg\]\:w-3>svg { width:calc(var(--spacing)*3) } .\[\&\>svg\]\:shrink-0>svg { flex-shrink:0 } .\[\&\>svg\]\:text-muted-foreground>svg { color:var(--muted-foreground) } .\[\&\>svg\]\:text-sidebar-accent-foreground>svg { color:var(--sidebar-accent-foreground) }
    .\[\&\>tr\]\:last\:border-b-0>tr:last-child { border-bottom-style:var(--tw-border-style); border-bottom-width:0 }
    [data-side=left][data-collapsible=offcanvas] .\[\[data-side\=left\]\[data-collapsible\=offcanvas\]_\&\]\:-right-2 { right:calc(var(--spacing)*-2) } [data-side=left][data-state=collapsed] .\[\[data-side\=left\]\[data-state\=collapsed\]_\&\]\:cursor-e-resize { cursor:e-resize }
    [data-side=right][data-collapsible=offcanvas] .\[\[data-side\=right\]\[data-collapsible\=offcanvas\]_\&\]\:-left-2 { left:calc(var(--spacing)*-2) } [data-side=right][data-state=collapsed] .\[\[data-side\=right\]\[data-state\=collapsed\]_\&\]\:cursor-w-resize { cursor:w-resize }
    @media (hover:hover) { a.\[a\&\]\:hover\:bg-accent:hover { background-color:var(--accent) } a.\[a\&\]\:hover\:bg-destructive\/90:hover { background-color:var(--destructive) } @supports (color:color-mix(in lab,red,red)) { a.\[a\&\]\:hover\:bg-destructive\/90:hover { background-color:color-mix(in oklab,var(--destructive)90%,transparent) } } a.\[a\&\]\:hover\:bg-primary\/90:hover { background-color:var(--primary) } @supports (color:color-mix(in lab,red,red)) { a.\[a\&\]\:hover\:bg-primary\/90:hover { background-color:color-mix(in oklab,var(--primary)90%,transparent) } } a.\[a\&\]\:hover\:bg-secondary\/90:hover { background-color:var(--secondary) } @supports (color:color-mix(in lab,red,red)) { a.\[a\&\]\:hover\:bg-secondary\/90:hover { background-color:color-mix(in oklab,var(--secondary)90%,transparent) } } a.\[a\&\]\:hover\:text-accent-foreground:hover { color:var(--accent-foreground) } }
}

/* Keyframes from the original CSS - for animations if any are used */
@keyframes pulse { 50% { opacity:.5 } }
@keyframes enter { 0% { opacity:var(--tw-enter-opacity,1); transform:translate3d(var(--tw-enter-translate-x,0),var(--tw-enter-translate-y,0),0)scale3d(var(--tw-enter-scale,1),var(--tw-enter-scale,1),var(--tw-enter-scale,1))rotate(var(--tw-enter-rotate,0)) } }
@keyframes exit { to { opacity:var(--tw-exit-opacity,1); transform:translate3d(var(--tw-exit-translate-x,0),var(--tw-exit-translate-y,0),0)scale3d(var(--tw-exit-scale,1),var(--tw-exit-scale,1),var(--tw-exit-scale,1))rotate(var(--tw-exit-rotate,0)) } }

/* =================================== */
/* END: FULL PROVIDED CSS BLOCK        */
/* =================================== */


/* --- Streamlit-Specific Overrides and Targeting --- */

/* Remove Streamlit's default header, footer, and main menu */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }

/* Style the primary Streamlit content wrapper */
/* This is the main container that Streamlit puts everything in */
div.block-container {
    padding-top: calc(var(--spacing) * 16) !important; /* Match padding from original site */
    padding-bottom: calc(var(--spacing) * 16) !important;
    padding-left: calc(var(--spacing) * 6) !important;
    padding-right: calc(var(--spacing) * 6) !important;
    max-width: 900px !important; /* Set max width */
    margin: auto !important; /* Center it */
    box-sizing: border-box;
}

/* Apply card styling to the main content area */
/* Target the first child div within the main block-container */
/* This assumes streamlit-shadcn-ui doesn't wrap everything itself */
/* You might need to inspect the rendered HTML to confirm this selector */
div.block-container > div:has(div[data-testid="stVerticalBlock"]) {
     background-color: var(--card); /* Use the defined card background */
     border-radius: var(--radius); /* Use the defined radius */
     box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2); /* Apply shadow */
     padding: calc(var(--spacing) * 8) !important; /* Internal padding within the card */
     color: var(--card-foreground); /* Text color inside the card */
     font-family: var(--font-geist-sans, ui-sans-serif, system-ui, sans-serif); /* Ensure font is applied */
}

/* Style Streamlit's generated headings within the main card */
/* Target specific heading elements inside the main card container */
div.block-container > div:has(div[data-testid="stVerticalBlock"]) h1 {
    color: var(--foreground) !important; /* Main title color */
    font-size: var(--text-3xl) !important; /* Large size for main title */
    font-weight: var(--font-weight-semibold) !important; /* Semi-bold */
    text-align: center !important;
    margin-bottom: calc(var(--spacing) * 2) !important;
    margin-top: 0 !important; /* Remove default top margin */
}

div.block-container > div:has(div[data-testid="stVerticalBlock"]) p:nth-of-type(1) { /* Assuming the first p is the subtitle */
    color: var(--muted-foreground) !important; /* Muted text color */
    font-size: var(--text-base) !important; /* Base size */
    text-align: center !important;
    margin-top: 0 !important;
    margin-bottom: calc(var(--spacing) * 8) !important; /* Space below subtitle */
}

/* Style Streamlit's generated h2 headings for sections */
div.block-container > div:has(div[data-testid="stVerticalBlock"]) h2 {
    color: var(--foreground) !important; /* Foreground color */
    font-size: var(--text-2xl) !important; /* 2xl size */
    font-weight: var(--font-weight-semibold) !important; /* Semi-bold */
    text-align: center !important;
    margin-top: calc(var(--spacing) * 8) !important; /* Space above section */
    margin-bottom: calc(var(--spacing) * 6) !important; /* Space below heading */
}

/* Adjust spacing and wrapping for Streamlit columns */
/* Target the flex container holding the columns created by st.columns */
div[data-testid="stVerticalBlock"] > div:has(div[data-testid="column"]) {
    gap: calc(var(--spacing) * 6) !important; /* Use gap variable */
    flex-wrap: wrap !important; /* Allow columns to wrap on smaller screens */
}
/* Ensure columns take roughly equal space and wrap nicely */
div[data-testid="column"] {
    flex: 1 1 200px !important; /* Flex-grow, flex-shrink, base-size */
    max-width: 100% !important; /* Ensure they don't exceed container */
}


/* Style the chart container generated by Streamlit */
/* st.line_chart is wrapped in a div with a specific class */
/* Apply styling to match the card background */
.stPlotlyChart {
    margin-top: calc(var(--spacing) * 8) !important; /* Space above */
    margin-bottom: calc(var(--spacing) * 8) !important; /* Space below */
    background-color: var(--muted) !important; /* Background color */
    padding: calc(var(--spacing) * 4) !important; /* Padding around chart */
    border-radius: calc(var(--radius) - 4px) !important; /* Border radius */
    /* Attempt to style internal chart elements based on provided CSS/Plotly structure */
    .xaxislayer-above text,
    .yaxislayer-above text {
        fill: var(--muted-foreground) !important; /* Axis text color */
        font-family: var(--font-geist-sans, ui-sans-serif, system-ui, sans-serif) !important; /* Axis text font */
        font-size: var(--text-xs) !important; /* Axis text size */
    }
     .gridlayer .x.lines,
     .gridlayer .y.lines {
         stroke: var(--border) !important; /* Grid line color */
     }
}

/* Style the output area box using a custom div */
.output-box {
    background-color: var(--muted); /* Muted background */
    color: var(--foreground); /* Light text color */
    padding: calc(var(--spacing) * 6); /* Padding */
    border-radius: var(--radius); /* Radius */
    margin-top: calc(var(--spacing) * 6);
    white-space: pre-wrap;
    word-wrap: break-word;
    border: 1px solid var(--border); /* Border */
    min-height: 150px;
    overflow-x: auto;
    font-family: var(--font-geist-sans, ui-sans-serif, system-ui, sans-serif); /* Ensure font */
    font-size: var(--text-base); /* Base text size */
    line-height: 1.5; /* Standard line height */
}


/* --- Specific streamlit-shadcn-ui component overrides/styling --- */
/* These might be needed if the default library styling isn't perfect or to apply specific theme variables */
/* Inspect the rendered HTML of the shadcn-ui components to find their classes/structure */
/* Examples (these are hypothetical selectors): */
.st-shadcn-metric-card {
    /* Styles for the metric card container if the library adds a specific class */
}
.st-shadcn-metric-card .title { /* Title within metric card */
     font-size: var(--text-sm); /* Adjust title size */
     color: var(--muted-foreground); /* Adjust title color */
     font-weight: var(--font-weight-normal); /* Adjust weight */
}
.st-shadcn-metric-card .content { /* Number/Value within metric card */
    font-size: var(--text-3xl); /* Adjust number size */
    color: var(--foreground); /* Adjust number color */
    font-weight: var(--font-weight-semibold); /* Adjust weight */
}
.st-shadcn-metric-card .description { /* Description within metric card */
    font-size: var(--text-sm); /* Adjust description size */
    color: var(--muted-foreground); /* Adjust description color */
}

/* Style the ui.text_area component */
.st-shadcn-textarea textarea { /* Hypothetical class */
     background-color: var(--background) !important; /* Dark background */
     color: var(--foreground) !important; /* Light text */
     border-color: var(--border) !important; /* Border */
     border-radius: var(--radius) !important; /* Radius */
     padding: calc(var(--spacing) * 4) !important; /* Padding */
     font-family: var(--font-geist-sans, ui-sans-serif, system-ui, sans-serif) !important; /* Font */
}

/* Style the ui.button component */
.st-shadcn-button button { /* Hypothetical class */
    background-color: var(--primary) !important;
    color: var(--primary-foreground) !important;
    border-radius: var(--radius) !important;
    font-weight: var(--font-weight-semibold) !important;
    /* Add other button styles if needed */
}


</style>
""",
    unsafe_allow_html=True,
)

# --- App Content ---

# The Streamlit main content block will be styled as the main card container
# set_page_config layout="wide" and the CSS for div.block-container handle overall centering
# The CSS for div.block-container > div:has(...) handles the main card styling

# Header Text (within the auto-styled main block)
st.markdown("# Unicorn 1B")  # Use markdown H1
st.markdown(
    "Unicorn 1B: Democratizing the 1 Billion Parameter Language Model"
)  # Use markdown P


# --- 4 Info Columns Section ---
st.markdown("## Key Metrics")  # Use markdown H2

# Using Streamlit columns for layout
# The CSS above targets the container of these columns and the columns themselves
cols = st.columns(4)

# Dummy data for the info cards
info_data = [
    {
        "title": "Parameters",
        "content": "1B+",
        "description": "",
    },  # Metric Card doesn't show description for these
    {"title": "Tokens/sec", "content": "100+", "description": ""},
    {"title": "Accuracy", "content": "95%", "description": ""},
    {"title": "Deployment", "content": "Edge", "description": ""},
]

# Populate columns with ui.metric_card
for i, col in enumerate(cols):
    with col:
        # Use the ui.metric_card component from the library
        # Note: The metric_card might need specific styling via CSS as shown in the injected block
        ui.metric_card(
            title=info_data[i]["title"],
            content=info_data[i]["content"],
            # description=info_data[i]['description'], # Unicorn site doesn't show desc here
            key=f"metric_card_{i}",  # Unique key for each component
        )


# --- Chart Area Section ---
st.markdown("## Performance Over Time")

# Dummy data for the chart
# Generate more realistic time series data
dates = pd.date_range(start="2023-01-01", periods=30, freq="D")
data_a = np.linspace(5000, 6000, 30) + np.random.randn(30) * 200
data_b = np.linspace(4000, 7000, 30) + np.random.randn(30) * 300

chart_data = pd.DataFrame(
    {"Date": dates, "Model A": data_a.cumsum(), "Unicorn 1B": data_b.cumsum()}
)

chart_data_melted = chart_data.melt("Date", var_name="Model", value_name="Performance")

# Render the chart
# The CSS above styles the .stPlotlyChart container to look like a card
# Use use_container_width=True to make it fill the column width
st.line_chart(
    chart_data_melted,
    x="Date",
    y="Performance",
    color="Model",
    use_container_width=True,
)


# --- Text Generation Interface Section ---
st.markdown("## Generate Text with Unicorn 1B")

# Use ui.text_area and ui.button if available in the library
# The CSS above attempts to style these selectors
prompt = ui.text_area(
    "Enter your prompt:",
    height=250,
    placeholder="e.g., Write a short story about a space-traveling cat...",
    key="prompt_input_ui",
)

# Button to trigger generation
if ui.button("Generate Text", key="generate_button_ui"):
    if prompt:
        # --- Placeholder Logic ---
        dummy_output = f"""
        Generating text based on your prompt:
        "{prompt.strip()}"

        ---
        [This is placeholder generated text simulating the output from the model.]

        The space-traveling cat, Astro, purred softly as the spaceship glided through the inky blackness. Stars twinkled like distant diamonds. Astro stretched, claws retracting into plush paws, and gazed out the main viewport. A nebula swirled in vibrant colors, a cosmic paint-by-number that only the universe could create. He remembered his days on Earth, chasing sunbeams and napping in cardboard boxes. Now, his box was a starship, and the sunbeams were alien light shows. A low meow escaped him, a sound lost in the hum of the ship. It was a good life, a curious life, a life spanning galaxies. He then proceeded to knock a valuable alien artifact off a console, because, well, he's a cat.
        """
        # Display the dummy output using a custom div with the output-box class
        st.markdown(
            f'<div class="output-box">{dummy_output}</div>', unsafe_allow_html=True
        )
    else:
        st.warning("Please enter a prompt before generating.")

# No custom closing divs needed for the main content block
