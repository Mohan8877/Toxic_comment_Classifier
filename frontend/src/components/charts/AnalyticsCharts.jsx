import React from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  PieChart,
  Pie,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from 'recharts';

const TOOLTIP_STYLE = {
  backgroundColor: '#111111',
  border: '1px solid #292929',
  borderRadius: '10px',
  color: '#FFFFFF',
  fontSize: '0.82rem',
};

const CATEGORY_COLORS = {
  toxic: '#EF4444',
  severe_toxic: '#B91C1C',
  obscene: '#EC4899',
  threat: '#F97316',
  insult: '#F59E0B',
  identity_hate: '#A855F7',
};

export function ToxicVsCleanChart({ toxic = 0, nonToxic = 0 }) {
  const data = [
    { name: 'Toxic', count: toxic, fill: '#EF4444' },
    { name: 'Non-Toxic', count: nonToxic, fill: '#22C55E' },
  ];

  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
        <CartesianGrid stroke="#222222" strokeDasharray="3 3" />
        <XAxis dataKey="name" stroke="#858585" fontSize={12} />
        <YAxis stroke="#858585" fontSize={12} allowDecimals={false} />
        <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
        <Bar dataKey="count" radius={[8, 8, 0, 0]} maxBarSize={64}>
          {data.map((entry) => (
            <Cell key={entry.name} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ToxicDonutChart({ toxic = 0, nonToxic = 0 }) {
  const total = toxic + nonToxic;
  const data =
    total > 0
      ? [
          { name: 'Toxic', value: toxic, color: '#EF4444' },
          { name: 'Non-Toxic', value: nonToxic, color: '#22C55E' },
        ]
      : [{ name: 'No Data', value: 1, color: '#292929' }];

  return (
    <ResponsiveContainer width="100%" height={240}>
      <PieChart>
        <Pie
          data={data}
          dataKey="value"
          nameKey="name"
          cx="50%"
          cy="50%"
          innerRadius={62}
          outerRadius={90}
          paddingAngle={total > 0 ? 4 : 0}
          stroke="none"
        >
          {data.map((entry) => (
            <Cell key={entry.name} fill={entry.color} />
          ))}
        </Pie>
        {total > 0 && <Tooltip contentStyle={TOOLTIP_STYLE} />}
      </PieChart>
    </ResponsiveContainer>
  );
}

export function CategoryDistributionChart({ distribution = {} }) {
  const data = Object.entries(distribution).map(([key, val]) => ({
    rawKey: key,
    name: key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase()),
    count: Number(val || 0),
    fill: CATEGORY_COLORS[key] || '#3B82F6',
  }));

  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ top: 10, right: 16, left: -10, bottom: 10 }}>
        <CartesianGrid stroke="#222222" strokeDasharray="3 3" />
        <XAxis dataKey="name" stroke="#858585" fontSize={11} interval={0} angle={-12} textAnchor="end" height={45} />
        <YAxis stroke="#858585" fontSize={12} allowDecimals={false} />
        <Tooltip contentStyle={TOOLTIP_STYLE} cursor={{ fill: 'rgba(255,255,255,0.03)' }} />
        <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={44}>
          {data.map((entry) => (
            <Cell key={entry.rawKey} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function SeverityDistributionChart({ comments = [] }) {
  const buckets = { Allow: 0, Flag: 0, 'Hide & Flag': 0 };
  for (const c of comments) {
    if (c.error) continue;
    const s = Number(c.toxicity_score || 0);
    if (s < 0.3) buckets.Allow += 1;
    else if (s < 0.75) buckets.Flag += 1;
    else buckets['Hide & Flag'] += 1;
  }
  const data = [
    { name: 'Allow (<0.30)', count: buckets.Allow, fill: '#22C55E' },
    { name: 'Flag (0.30–0.74)', count: buckets.Flag, fill: '#F97316' },
    { name: 'Hide & Flag (≥0.75)', count: buckets['Hide & Flag'], fill: '#EF4444' },
  ];

  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
        <CartesianGrid stroke="#222222" strokeDasharray="3 3" />
        <XAxis dataKey="name" stroke="#858585" fontSize={11} />
        <YAxis stroke="#858585" fontSize={12} allowDecimals={false} />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Bar dataKey="count" radius={[6, 6, 0, 0]} maxBarSize={56}>
          {data.map((entry) => (
            <Cell key={entry.name} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ActivityAreaChart({ activityByDay = {} }) {
  const data = Object.entries(activityByDay).map(([day, count]) => ({
    day,
    count: Number(count || 0),
  }));

  if (!data.length) {
    return (
      <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', paddingTop: '1rem' }}>
        Activity time-series will appear after classifications are recorded.
      </p>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={240}>
      <AreaChart data={data} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
        <defs>
          <linearGradient id="infoBlueGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#3B82F6" stopOpacity={0.45} />
            <stop offset="95%" stopColor="#3B82F6" stopOpacity={0.02} />
          </linearGradient>
        </defs>
        <CartesianGrid stroke="#222222" strokeDasharray="3 3" />
        <XAxis dataKey="day" stroke="#858585" fontSize={11} />
        <YAxis stroke="#858585" fontSize={12} allowDecimals={false} />
        <Tooltip contentStyle={TOOLTIP_STYLE} />
        <Area type="monotone" dataKey="count" stroke="#3B82F6" strokeWidth={2} fill="url(#infoBlueGrad)" />
      </AreaChart>
    </ResponsiveContainer>
  );
}
