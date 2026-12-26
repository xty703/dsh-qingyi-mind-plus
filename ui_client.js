// DSH 客户端 UI 入口：在左侧边栏注册「清漪记忆」图标，并在主面板满屏嵌入只读记忆面板。
window.__ModuleLoader__.load({
  id: 'dsh-qingyi-mind',
  factory(require) {
    const React = require('react')
    const h = React.createElement

    const PANEL_ID = 'qingyi-mind'
    const VIEWER_URL = 'http://127.0.0.1:8765/'

    function QingyiIcon(props) {
      const size = (props && props.size) || 18
      return h(
        'svg',
        {
          width: size,
          height: size,
          viewBox: '0 0 24 24',
          fill: 'none',
          'aria-hidden': true,
          style: { display: 'block' },
        },
        h('path', {
          d: 'M12 3.5C12 3.5 9.4 6.9 9.4 8.95a2.6 2.6 0 0 0 5.2 0C14.6 6.9 12 3.5 12 3.5Z',
          fill: 'currentColor',
        }),
        h('ellipse', {
          cx: 12,
          cy: 16.2,
          rx: 4.5,
          ry: 1.5,
          stroke: 'currentColor',
          strokeWidth: 1.5,
        }),
        h('path', {
          d: 'M4.5 16.4a7.8 2.9 0 0 0 15 0',
          stroke: 'currentColor',
          strokeOpacity: 0.55,
          strokeWidth: 1.4,
          strokeLinecap: 'round',
        }),
      )
    }

    function QingyiMainPanel() {
      const [reloadKey, setReloadKey] = React.useState(0)
      return h(
        'div',
        {
          style: {
            width: '100%',
            height: '100%',
            display: 'flex',
            flexDirection: 'column',
            position: 'relative',
            background: 'var(--bg-canvas, transparent)',
          },
        },
        h('iframe', {
          key: reloadKey,
          src: VIEWER_URL,
          title: '清漪记忆',
          style: {
            width: '100%',
            height: '100%',
            flex: '1 1 auto',
            border: 'none',
            display: 'block',
          },
        }),
        h(
          'button',
          {
            type: 'button',
            onClick: () => setReloadKey((k) => k + 1),
            title: '刷新清漪面板',
            style: {
              position: 'absolute',
              right: 14,
              bottom: 14,
              padding: '4px 10px',
              fontSize: 11.5,
              borderRadius: 8,
              border: '1px solid rgba(127, 127, 127, 0.22)',
              background: 'rgba(127, 127, 127, 0.1)',
              color: 'inherit',
              cursor: 'pointer',
              opacity: 0.55,
            },
          },
          '刷新',
        ),
      )
    }

    return {
      inject: ['slots'],
      apply(ctx) {
        ctx.slots.inject('sidebar.panellist', () =>
          ctx.slots.register(
            {
              name: 'sidebar.panellist',
              id: PANEL_ID,
              order: 20,
              label: '清漪记忆',
            },
            QingyiIcon,
          ),
        )
        ctx.slots.inject('main', () =>
          ctx.slots.register(
            {
              name: 'main',
              key: PANEL_ID,
            },
            QingyiMainPanel,
          ),
        )
      },
    }
  },
})
