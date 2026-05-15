"""
ФНС — Тестовое задание: Выявление аномалий в финансовой отчётности
Автор: Серебряков Михаил
Дата: май 2026

Для запуска в Google Colab добавьте в первую ячейку:
    !pip install pandas numpy matplotlib seaborn
    from google.colab import files
    uploaded = files.upload()  # загрузить test_dataset.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─── 0. ЗАГРУЗКА ДАННЫХ ────────────────────────────────────────────────────
df = pd.read_csv('test_dataset.csv')
print(f"Загружено: {df.shape[0]} записей, {df['company_id'].nunique()} компаний, "
      f"годы: {sorted(df['year'].unique())}")

# ─── 1. АРИФМЕТИЧЕСКАЯ ВЕРИФИКАЦИЯ ────────────────────────────────────────
df['check_gross'] = (df['gross_profit'] - (df['revenue'] - df['cost_of_goods'])).abs()
df['check_oper']  = (df['operating_profit'] - (df['gross_profit'] - df['opex'])).abs()

arith_errors = df[(df['check_gross'] > 1) | (df['check_oper'] > 1)]
print(f"\n[1] Арифметические ошибки в отчётности: {len(arith_errors)}")

# ─── 2. АНОМАЛИЯ: ЗАНИЖЕННАЯ НАЛОГОВАЯ НАГРУЗКА ──────────────────────────
df['tax_rate'] = np.where(df['net_profit'] > 0,
                          df['taxes_paid'] / df['net_profit'],
                          np.nan)

median_tax = df.loc[df['net_profit'] > 0, 'tax_rate'].median()
print(f"\n[2] Медианная налоговая нагрузка: {median_tax:.1%}")

low_tax = df[(df['net_profit'] > 0) & (df['tax_rate'] < 0.05)].copy()
print(f"    Компаний с нагрузкой <5%: {low_tax['company_id'].nunique()}")

low_tax_summary = (low_tax.groupby('company_name')
                   .agg(avg_tax_rate=('tax_rate','mean'),
                        total_profit=('net_profit','sum'),
                        total_taxes=('taxes_paid','sum'))
                   .sort_values('total_profit', ascending=False))
print(low_tax_summary.head(5).to_string())

# ─── 3. АНОМАЛИЯ: ДИВИДЕНДЫ ПРИ УБЫТКАХ ─────────────────────────────────
div_neg = df[(df['dividends_paid'] > 0) & (df['net_profit'] < 0)].copy()
print(f"\n[3] Записей с дивидендами при убытке: {len(div_neg)}")
print(f"    Уникальных компаний: {div_neg['company_id'].nunique()}")

div_neg_company = (div_neg.groupby('company_name')
                   .agg(years_count=('year','count'),
                        total_dividends=('dividends_paid','sum'),
                        total_loss=('net_profit','sum'))
                   .sort_values('total_dividends', ascending=False))
print("\nТоп компаний (дивиденды при убытке):")
print(div_neg_company.head(8).to_string())

# ─── 4. АНОМАЛИЯ: СВЯЗАННЫЕ ГРУППЫ ───────────────────────────────────────
# 4a. Учредители с множеством компаний
founder_count = df.groupby('founder_id')['company_id'].nunique().reset_index()
founder_count.columns = ['founder_id', 'company_count']
big_founders = founder_count[founder_count['company_count'] >= 5].sort_values('company_count', ascending=False)
print(f"\n[4] Учредителей с 5+ компаниями: {len(big_founders)}")
print(big_founders.to_string())

# 4b. Один адрес + разные регионы = признак номинальных структур
addr_groups = (df.groupby(['founder_id','address_hash'])
               .agg(companies=('company_id','nunique'),
                    regions=('region','nunique'))
               .reset_index())
suspicious_addr = addr_groups[(addr_groups['companies'] >= 3) & (addr_groups['regions'] >= 2)]
print(f"\n    Групп с единым адресом и разными регионами: {len(suspicious_addr)}")
print(suspicious_addr.to_string())

# ─── 5. АНОМАЛИЯ: ФОТ > ВЫРУЧКИ ──────────────────────────────────────────
df['payroll_ratio'] = df['payroll_fund'] / df['revenue']
extreme_payroll = df[df['payroll_ratio'] > 1.0]
high_payroll    = df[df['payroll_ratio'] > 0.5]
print(f"\n[5] ФОТ > 100% выручки: {len(extreme_payroll)} записей, "
      f"{extreme_payroll['company_id'].nunique()} компаний")
print(f"    ФОТ > 50% выручки:  {len(high_payroll)} записей")

worst_payroll = (extreme_payroll.groupby('company_name')
                 .agg(avg_ratio=('payroll_ratio','mean'))
                 .sort_values('avg_ratio', ascending=False))
print(worst_payroll.head(5).to_string())

# ─── 6. АНОМАЛИЯ: РОСТ ВЫРУЧКИ БЕЗ РОСТА ПЕРСОНАЛА ──────────────────────
pivot = df.pivot_table(index='company_id', columns='year',
                       values=['revenue', 'headcount'], aggfunc='first')
pivot.columns = ['_'.join([str(c) for c in col]) for col in pivot.columns]
pivot = pivot.dropna()

# Имя компании — берём из отдельного справочника
names = df[['company_id','company_name']].drop_duplicates().set_index('company_id')
pivot = pivot.join(names)

pivot['rev_growth'] = pivot['revenue_2025'] / pivot['revenue_2023']
pivot['hc_growth']  = pivot['headcount_2025'] / pivot['headcount_2023']

anomalies_growth = pivot[(pivot['rev_growth'] > 3) & (pivot['hc_growth'] < 1.2)].copy()
anomalies_growth = anomalies_growth.sort_values('rev_growth', ascending=False)
print(f"\n[6] Рост выручки 3x+ при стабильной численности: {len(anomalies_growth)}")
print(anomalies_growth[['company_name','rev_growth','hc_growth']].head(8).to_string())

# ─── 7. СВОДНЫЙ РЕЕСТР РИСКОВ ─────────────────────────────────────────────
risk_registry = {
    'Дивиденды при убытке':              div_neg['company_id'].nunique(),
    'Связанные группы (6+ компаний)':   len(big_founders),
    'Низкая налоговая нагрузка (<5%)':  low_tax['company_id'].nunique(),
    'Рост выручки без персонала (3x+)': len(anomalies_growth),
    'ФОТ превышает выручку':            extreme_payroll['company_id'].nunique(),
    'Арифм. ошибки в отчётности':       arith_errors['company_id'].nunique(),
}

print("\n\n=== СВОДНЫЙ РЕЕСТР РИСКОВ ===")
for risk, count in sorted(risk_registry.items(), key=lambda x: -x[1]):
    print(f"  {risk:<40} {count:>4} компаний/групп")

# ─── 8. ВИЗУАЛИЗАЦИЯ ──────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 12))
fig.patch.set_facecolor('white')
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.45)
ACCENT  = '#c0392b'
BLUE    = '#2471a3'
YELLOW  = '#d4ac0d'
TEXT_C  = '#222222'
PANEL_C = '#f8f9fa'

def panel(ax):
    ax.set_facecolor(PANEL_C)
    for s in ax.spines.values():
        s.set_color('#cccccc')
    ax.tick_params(colors=TEXT_C, labelsize=8)
    ax.xaxis.label.set_color(TEXT_C)
    ax.yaxis.label.set_color(TEXT_C)
    ax.title.set_color(TEXT_C)

# --- Panel 1: Tax rate distribution
ax1 = fig.add_subplot(gs[0, 0])
valid_tax = df.loc[(df['net_profit'] > 0) & (df['tax_rate'] < 2), 'tax_rate']
ax1.hist(valid_tax, bins=50, color=BLUE, edgecolor='none', alpha=0.85)
ax1.axvline(0.05, color=ACCENT, linewidth=2, linestyle='--', label='Порог 5%')
ax1.axvline(valid_tax.median(), color=YELLOW, linewidth=1.5, linestyle=':', label=f'Медиана {valid_tax.median():.0%}')
ax1.set_title('Распределение налоговой нагрузки')
ax1.set_xlabel('Налоги / Прибыль')
ax1.set_ylabel('Количество записей')
ax1.legend(fontsize=7, labelcolor=TEXT_C, framealpha=0.3)
panel(ax1)

# --- Panel 2: Dividends vs net profit scatter
ax2 = fig.add_subplot(gs[0, 1])
normal_div = df[(df['dividends_paid'] > 0) & (df['net_profit'] >= 0)]
anomaly_div = df[(df['dividends_paid'] > 0) & (df['net_profit'] < 0)]
ax2.scatter(normal_div['net_profit']/1e6, normal_div['dividends_paid']/1e6,
            alpha=0.4, s=15, color=BLUE, label='Норма')
ax2.scatter(anomaly_div['net_profit']/1e6, anomaly_div['dividends_paid']/1e6,
            alpha=0.9, s=40, color=ACCENT, label=f'Аномалия ({len(anomaly_div)})', zorder=5)
ax2.axvline(0, color=TEXT_C, linewidth=0.8, linestyle='--', alpha=0.5)
ax2.set_title('Дивиденды vs Чистая прибыль')
ax2.set_xlabel('Чистая прибыль, млн руб.')
ax2.set_ylabel('Дивиденды, млн руб.')
ax2.legend(fontsize=7, labelcolor=TEXT_C, framealpha=0.3)
panel(ax2)

# --- Panel 3: Related groups by year
ax3 = fig.add_subplot(gs[0, 2])
top_founders = big_founders.head(3)['founder_id'].tolist()
for i, fnd in enumerate(top_founders):
    grp = df[df['founder_id'] == fnd].groupby('year')['revenue'].sum() / 1e9
    ax3.bar(grp.index + (i-1)*0.25, grp.values, width=0.25,
            label=fnd, alpha=0.85,
            color=[ACCENT, YELLOW, '#4cc9f0'][i])
ax3.set_title('Совокупная выручка связанных групп')
ax3.set_xlabel('Год')
ax3.set_ylabel('Выручка, млрд руб.')
ax3.legend(fontsize=7, labelcolor=TEXT_C, framealpha=0.3)
ax3.set_xticks([2023, 2024, 2025])
panel(ax3)

# --- Panel 4: Payroll/Revenue by sector (top sectors)
ax4 = fig.add_subplot(gs[1, 0])
sector_payroll = (df.groupby('okved_section')['payroll_ratio'].median()
                  .sort_values(ascending=False).head(10))
bars = ax4.barh(range(len(sector_payroll)), sector_payroll.values, color=BLUE)
for idx, v in enumerate(sector_payroll.values):
    if v > 1.0:
        bars[idx].set_color(ACCENT)
ax4.set_yticks(range(len(sector_payroll)))
labels = [s[:22] + '…' if len(s) > 22 else s for s in sector_payroll.index]
ax4.set_yticklabels(labels, fontsize=7)
ax4.axvline(1.0, color=ACCENT, linewidth=1.5, linestyle='--', alpha=0.7)
ax4.set_title('Медиана ФОТ/Выручка по секторам')
ax4.set_xlabel('ФОТ / Выручка')
panel(ax4)

# --- Panel 5: Revenue growth vs headcount growth
ax5 = fig.add_subplot(gs[1, 1])
ax5.scatter(pivot['hc_growth'], pivot['rev_growth'],
            alpha=0.35, s=15, color=BLUE)
anomaly_pts = pivot[(pivot['rev_growth'] > 3) & (pivot['hc_growth'] < 1.2)]
ax5.scatter(anomaly_pts['hc_growth'], anomaly_pts['rev_growth'],
            alpha=0.95, s=50, color=ACCENT, zorder=5,
            label=f'Аномалия ({len(anomaly_pts)})')
ax5.axhline(3, color=YELLOW, linewidth=1, linestyle='--', alpha=0.6)
ax5.axvline(1.2, color=YELLOW, linewidth=1, linestyle='--', alpha=0.6)
ax5.set_title('Рост выручки vs Рост численности')
ax5.set_xlabel('Рост численности (2023→2025)')
ax5.set_ylabel('Рост выручки (2023→2025)')
ax5.legend(fontsize=7, labelcolor=TEXT_C, framealpha=0.3)
panel(ax5)

# --- Panel 6: Summary risk registry
ax6 = fig.add_subplot(gs[1, 2])
risks = list(risk_registry.keys())
counts = list(risk_registry.values())
colors_bar = [ACCENT if c >= 10 else BLUE for c in counts]
sorted_pairs = sorted(zip(counts, risks, colors_bar), key=lambda x: x[0])
counts_s, risks_s, colors_s = zip(*sorted_pairs)
bars6 = ax6.barh(range(len(risks_s)), counts_s, color=colors_s, alpha=0.85)
ax6.set_yticks(range(len(risks_s)))
ax6.set_yticklabels(risks_s, fontsize=7)
for bar, val in zip(bars6, counts_s):
    ax6.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2,
             str(val), va='center', color=TEXT_C, fontsize=8)
ax6.set_title('Сводный реестр рисков')
ax6.set_xlabel('Количество компаний/групп')
panel(ax6)

fig.suptitle('Анализ аномалий финансовой отчётности (500 компаний, 2023–2025)',
             color='#222222', fontsize=13, fontweight='bold', y=0.98)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('analytics_report.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()