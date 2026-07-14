import { defineConfig } from 'vitepress'

// Config for the spot_caller docs (VitePress, same as pciSeq_3d). The site is
// served from a subpath on GitHub Pages, hence base.
export default defineConfig({
  title: 'spot_caller',
  description: 'Label-free gene caller for in situ sequencing spots',
  lang: 'en-US',

  // Project site at https://acycliq.github.io/spot_caller/
  base: '/spot_caller/',

  // light by default, with the toggle still available (respects the OS too)
  appearance: true,

  // don't die on a bad link while the docs are still being written
  ignoreDeadLinks: true,

  head: [
    ['meta', { name: 'theme-color', content: '#8FB8DE' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:title', content: 'spot_caller' }],
    ['meta', { property: 'og:description', content: 'Label-free gene caller for in situ sequencing spots' }],
  ],

  themeConfig: {
    nav: [
      { text: 'Docs', link: '/' },
      { text: 'How it works', link: '/how-it-works' },
      { text: 'Reference', link: '/reference' },
    ],

    sidebar: [
      { text: 'Introduction', link: '/' },
      { text: 'How it works', link: '/how-it-works' },
      { text: 'Reference', link: '/reference' },
    ],

    socialLinks: [
      { icon: 'github', link: 'https://github.com/acycliq/spot_caller' },
    ],

    editLink: {
      pattern: 'https://github.com/acycliq/spot_caller/edit/master/website/docs/:path',
      text: 'Edit this page on GitHub',
    },

    footer: {
      message: 'Built with VitePress.',
      copyright: 'Copyright © 2026 acycliq',
    },

    search: {
      provider: 'local',
    },
  },
})
