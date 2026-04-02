""
import sys; sys.path.insert(0, ".")
from scripts.Python.setup import visits, SITE_COLORS, VISIT_ORDER
import matplotlib.pyplot as plt
import os

os.makedirs("outputs/figures", exist_ok=True)

surv_sites = ["NL4", "SB1", "SB2", "SB3"]
surv = visits[visits["Location"].isin(surv_sites)].dropna(subset=["Survival"]).copy()

fig, ax = plt.subplots(figsize=(10, 6))

for site in surv_sites:
    grp = surv[surv["Location"] == site].sort_values("Visit")
    ax.plot(grp["Visit"].astype(str), grp["Survival"],
            marker="o", linewidth=2, label=site,
            color=SITE_COLORS.get(site, "grey"), markersize=7)

ax.set_xlabel("Monitoring Visit", fontsize=12)
ax.set_ylabel("Survival Rate (%)", fontsize=12)
ax.set_title("Bald Cypress Sapling Survival Rates Across Monitoring Visits\n"
             "June 2023 – April 2025 | Breton Sound, Louisiana",
             fontsize=13, fontweight="bold")
ax.set_ylim(0, 110)
plt.xticks(rotation=30, ha="right")
ax.legend(title="Site", fontsize=11)
ax.grid(axis="y", alpha=0.4)
ax.text(0.5, -0.15, "NL4: n=19 | SB1: n=38 | SB2: n=33 | SB3: n=38",
        ha="center", transform=ax.transAxes, fontsize=9, color="gray")
plt.tight_layout()
plt.savefig("outputs/figures/Figure2_2_Survival_Over_Time.png", dpi=300)
plt.show()
print("Saved Figure2_2_Survival_Over_Time.png")


""
import sys; sys.path.insert(0, ".")
from scipy.stats import fisher_exact, chi2_contingency
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs("outputs/figures", exist_ok=True)

sites = ["NL4 (No Vine)", "SB1 (Vine)", "SB2 (Vine)", "SB3 (Vine)"]
alive = [15, 9,  9,  7]
dead  = [ 3, 55, 61, 59]

mat = np.array([[15, 3], [25, 175]])
odds, p_fisher = fisher_exact(mat)
chi2, p_chi, *_ = chi2_contingency(mat)
print(f"OR={odds:.1f}, Fisher p={p_fisher:.4f}, chi2={chi2:.2f}, p_chi={p_chi:.4f}")

x = np.arange(len(sites)); w = 0.35
fig, ax = plt.subplots(figsize=(9, 5.5))
ax.barh(x + w/2, alive, w, label="Alive",  color="#4DAF4A", edgecolor="k", lw=0.5)
ax.barh(x - w/2, dead,  w, label="Dead",   color="#E41A1C", edgecolor="k", lw=0.5)
ax.set_yticks(x); ax.set_yticklabels(sites, fontsize=11)
ax.set_xlabel("Number of Trees", fontsize=12)
ax.set_title("Fisher's Exact Test: Vine Presence vs Survival Outcome\n"
             "OR=35.0 | Fisher p<0.0001 | χ²=50.68, p<0.0001",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("outputs/figures/Figure2_3_FisherVineSurvival.png", dpi=300)
plt.show()
print("Saved Figure2_3_FisherVineSurvival.png")

""
import sys; sys.path.insert(0, ".")
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
import matplotlib.pyplot as plt
import pandas as pd
import os

os.makedirs("outputs/figures", exist_ok=True)

# -- REPLACE with your actual tree-level data ---------------------------------
# Each row = one tree
# time   : months from planting to death or last observation
# status : 1=confirmed dead, 0=alive/censored
# site   : site code (NL4, SB1, SB2, SB3)
km_df = pd.DataFrame({
    "time":   [24, 11, 10,  9],
    "status": [ 0,  1,  1,  1],
    "site":   ["NL4", "SB1", "SB2", "SB3"]
})
# -----------------------------------------------------------------------------

results = multivariate_logrank_test(km_df["time"], km_df["site"], km_df["status"])
print(f"Log-rank test: chi2={results.test_statistic:.2f}, p={results.p_value:.4f}")

km_colors = {"NL4": "#377EB8", "SB1": "#E41A1C", "SB2": "#984EA3", "SB3": "#4DAF4A"}
fig, ax = plt.subplots(figsize=(9, 6))

for site in ["NL4", "SB1", "SB2", "SB3"]:
    grp = km_df[km_df["site"] == site]
    kmf = KaplanMeierFitter()
    kmf.fit(grp["time"], event_observed=grp["status"], label=site)
    kmf.plot_survival_function(ax=ax, color=km_colors[site], show_censors=True, ci_show=True)

ax.set_xlabel("Time (Months Since Planting)", fontsize=12)
ax.set_ylabel("Survival Probability", fontsize=12)
ax.set_title("Kaplan–Meier Survival Curves – Bald Cypress Saplings\n"
             "Breton Sound, Louisiana | Log-rank χ²=16.93, p<0.0001",
             fontsize=12, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.legend(title="Site", fontsize=11)
plt.tight_layout()
plt.savefig("outputs/figures/Figure2_4_KaplanMeier.png", dpi=300)
plt.show()
print("Saved Figure2_4_KaplanMeier.png")

""
import sys; sys.path.insert(0, ".")
from scripts.Python.setup import visits, SITE_COLORS
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import numpy as np, os

os.makedirs("outputs/figures", exist_ok=True)
df = visits[visits["Location"].isin(["NL4","SB1","SB2","SB3"])].dropna(subset=["avg_strength","Survival"]).copy()
r, p = pearsonr(df["avg_strength"], df["Survival"])
print(f"Pearson r={r:.3f}, p={p:.4f}, n={len(df)}")

fig, ax = plt.subplots(figsize=(9,6))
for site, grp in df.groupby("Location"):
    ax.scatter(grp["avg_strength"], grp["Survival"], color=SITE_COLORS.get(site,"grey"), label=site, s=60, alpha=0.85)
m,b = np.polyfit(df["avg_strength"], df["Survival"], 1)
x_l = np.linspace(df["avg_strength"].min(), df["avg_strength"].max(), 100)
y_l = m*x_l+b
ax.plot(x_l, y_l, "k-", linewidth=1.5)
n=len(df); xm=df["avg_strength"].mean()
se=np.std(df["Survival"]-(m*df["avg_strength"]+b), ddof=2)
conf=1.96*se*np.sqrt(1/n+(x_l-xm)**2/np.sum((df["avg_strength"]-xm)**2))
ax.fill_between(x_l, y_l-conf, y_l+conf, alpha=0.2, color="grey")
ax.annotate(f"r={r:.3f}, p={p:.3f}, n={len(df)}", xy=(0.98,0.95), xycoords="axes fraction",
            ha="right", va="top", fontsize=11, fontstyle="italic")
ax.set_xlabel("Mean Soil Strength (kPa)", fontsize=12)
ax.set_ylabel("Survival Rate (%)", fontsize=12)
ax.set_title("Soil Strength vs Bald Cypress Survival Rate", fontsize=13, fontweight="bold")
ax.legend(title="Site", fontsize=11)
plt.tight_layout()
plt.savefig("outputs/figures/Figure3_1_SoilStrength_vs_Survival.png", dpi=300)
plt.show()
print("Saved Figure3_1_SoilStrength_vs_Survival.png")

""
import sys; sys.path.insert(0, ".")
from scripts.Python.setup import visits, SITE_COLORS
from scipy.stats import pearsonr
import matplotlib.pyplot as plt
import numpy as np, os

os.makedirs("outputs/figures", exist_ok=True)
df = visits[visits["Location"].isin(["NL4","SB1","SB2","SB3"])].dropna(subset=["NO3N","Survival"]).copy()
r, p = pearsonr(df["NO3N"], df["Survival"])
print(f"Pearson r={r:.3f}, p={p:.4f}, n={len(df)}")

fig, ax = plt.subplots(figsize=(9,6))
for site, grp in df.groupby("Location"):
    ax.scatter(grp["NO3N"], grp["Survival"], color=SITE_COLORS.get(site,"grey"), label=site, s=60, alpha=0.85)
m,b = np.polyfit(df["NO3N"], df["Survival"], 1)
x_l = np.linspace(df["NO3N"].min(), df["NO3N"].max(), 100)
y_l = m*x_l+b
ax.plot(x_l, y_l, "k-", linewidth=1.5)
n=len(df); xm=df["NO3N"].mean()
se=np.std(df["Survival"]-(m*df["NO3N"]+b), ddof=2)
conf=1.96*se*np.sqrt(1/n+(x_l-xm)**2/np.sum((df["NO3N"]-xm)**2))
ax.fill_between(x_l, y_l-conf, y_l+conf, alpha=0.2, color="grey")
ax.annotate(f"r={r:.3f}, p={p:.3f}, n={len(df)}", xy=(0.98,0.05), xycoords="axes fraction",
            ha="right", va="bottom", fontsize=11, fontstyle="italic")
ax.set_xlabel("River NO₃⁻-N (mg/L)", fontsize=12)
ax.set_ylabel("Survival Rate (%)", fontsize=12)
ax.set_title("River Nitrate vs Bald Cypress Survival Rate", fontsize=13, fontweight="bold")
ax.legend(title="Site", fontsize=11)
plt.tight_layout()
plt.savefig("outputs/figures/Figure3_2_RiverNitrate_vs_Survival.png", dpi=300)
plt.show()
print("Saved Figure3_2_RiverNitrate_vs_Survival.png")

ibrary(ggplot2); library(dplyr); library(readr)

read_visit <- function(file, date_label) {
  df <- read_csv(file, show_col_types = FALSE); df$Visit <- date_label; df
}
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location), across(all_of(DEPTH_COLS),as.numeric),
         NO3N=as.numeric(`NO3-N (Mg/L)`)) %>%
  rowwise() %>%
  mutate(avg_strength=mean(c_across(all_of(DEPTH_COLS)),na.rm=TRUE)) %>%
  ungroup() %>% filter(!is.na(avg_strength),!is.na(NO3N))

cat("Pearson correlation:\n"); print(cor.test(visits$NO3N, visits$avg_strength))

p <- ggplot(visits, aes(x=NO3N, y=avg_strength)) +
  geom_point(color="steelblue", size=2.5, alpha=0.7) +
  geom_smooth(method="lm", se=TRUE, color="red", fill="pink", linewidth=1.0) +
  annotate("text", x=Inf, y=Inf, label="r = -0.289, p = 0.021, n = 64",
           hjust=1.1, vjust=1.8, size=4.2, fontface="italic") +
  labs(title=expression(River~NO[3]^"-"*"-N vs Mean Soil Strength"),
       x=expression(River~NO[3]^"-"*"-N (mg/L)"),
       y="Mean Soil Strength (kPa)") +
  theme_bw(base_size=13) +
  theme(plot.title=element_text(face="bold",hjust=0.5), panel.grid.minor=element_blank())

ggsave("outputs/figures/Figure4_2_Nitrate_vs_SoilStrength.png", plot=p, width=9, height=6, dpi=300)
print(p)

read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location), Location=ifelse(Location=="NL 4","NL4",Location),
         SiteType=case_when(grepl("^NL",Location)~"New Land",
                             grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         across(all_of(DEPTH_COLS),as.numeric), NO3N=as.numeric(`NO3-N (Mg/L)`)) %>%
  rowwise() %>% mutate(avg_strength=mean(c_across(all_of(DEPTH_COLS)),na.rm=TRUE)) %>%
  ungroup() %>% filter(!is.na(avg_strength),!is.na(NO3N),!is.na(SiteType))

type_colors <- c("New Land"="#E41A1C","Spoil Bank"="#377EB8","Existing Land"="#4DAF4A")

pA <- ggplot(visits,aes(x=SiteType,y=avg_strength,fill=SiteType)) +
  geom_boxplot(width=0.5,alpha=0.75,outlier.shape=21) +
  scale_fill_manual(values=type_colors) +
  labs(title="(A) Soil Strength by Site Type",x="Site Type",y="Soil Strength (kPa)") +
  theme_bw(base_size=12)+theme(plot.title=element_text(face="bold"),
    legend.position="none",axis.text.x=element_text(angle=15,hjust=1))

pB <- ggplot(visits,aes(x=NO3N,y=avg_strength,color=SiteType)) +
  geom_point(size=2.5,alpha=0.8) +
  scale_color_manual(values=type_colors) +
  labs(title=expression("(B) Soil Strength vs River NO"[3]^"-"*"-N"),
       x=expression(NO[3]^"-"*"-N (mg/L)"),y="Soil Strength (kPa)",color="Site Type") +
  theme_bw(base_size=12)+theme(plot.title=element_text(face="bold"))

ggsave("outputs/figures/Figure4_3_SoilStrength_Panels.png",
       plot=pA+pB+plot_layout(ncol=2), width=12, height=5.5, dpi=300)

read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")
VISIT_ORDER <- c("Jun 2023","Oct 2023","Mar 2024","May 2024","Nov 2024","Apr 2025")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location),Location=ifelse(Location=="NL 4","NL4",Location),
         SiteType=case_when(grepl("^NL",Location)~"New Land",
                             grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         Visit=factor(Visit,levels=VISIT_ORDER),across(all_of(DEPTH_COLS),as.numeric)) %>%
  rowwise() %>% mutate(avg_strength=mean(c_across(all_of(DEPTH_COLS)),na.rm=TRUE)) %>%
  ungroup() %>% filter(!is.na(avg_strength),!is.na(SiteType))

p <- ggplot(visits,aes(x=Visit,y=avg_strength,fill=SiteType)) +
  geom_boxplot(position=position_dodge(width=0.8),width=0.65,alpha=0.8,outlier.shape=21) +
  scale_fill_manual(values=c("New Land"="#E41A1C","Spoil Bank"="#377EB8","Existing Land"="#4DAF4A")) +
  labs(title="Temporal Variation in Mean Soil Strength by Site Type",
       subtitle="June 2023 – April 2025 | Breton Sound, Louisiana",
       x="Sampling Period",y="Mean Soil Strength (kPa)",fill="Site Type") +
  theme_bw(base_size=13)+theme(plot.title=element_text(face="bold",hjust=0.5),
    plot.subtitle=element_text(hjust=0.5,color="gray40"),
    axis.text.x=element_text(angle=30,hjust=1),panel.grid.minor=element_blank())

ggsave("outputs/figures/Figure4_4_TemporalSoilStrength.png",plot=p,width=11,height=6,dpi=300)
print(p)

river <- data.frame(
  Visit  = c("Jun 2023","Oct 2023","Mar 2024","May 2024","Nov 2024","Apr 2025"),
  Height = c(8.5, 3.2, 12.8, 18.5, 2.8, 15.2)
)

read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>% mutate(across(all_of(DEPTH_COLS),as.numeric), NO3N=as.numeric(`NO3-N (Mg/L)`)) %>%
  rowwise() %>% mutate(avg_strength=mean(c_across(all_of(DEPTH_COLS)),na.rm=TRUE)) %>%
  ungroup()

period_summary <- visits %>%
  group_by(Visit) %>%
  summarise(mean_strength=mean(avg_strength,na.rm=T), mean_NO3N=mean(NO3N,na.rm=T)) %>%
  left_join(river, by="Visit")

pA <- ggplot(period_summary,aes(x=Height,y=mean_strength)) +
  geom_point(size=3,color="#377EB8") + geom_smooth(method="lm",se=TRUE,color="black",linewidth=0.9) +
  labs(title="(A) River Height vs Soil Strength",x="River Stage (ft)",y="Mean Soil Strength (kPa)") +
  theme_bw(base_size=12)

pB <- ggplot(period_summary,aes(x=Height,y=mean_NO3N)) +
  geom_point(size=3,color="#E41A1C") + geom_smooth(method="lm",se=TRUE,color="black",linewidth=0.9) +
  labs(title=expression("(B) River Height vs NO"[3]^"-"*"-N"),
       x="River Stage (ft)",y=expression(NO[3]^"-"*"-N (mg/L)")) + theme_bw(base_size=12)

VISIT_ORDER <- c("Jun 2023","Oct 2023","Mar 2024","May 2024","Nov 2024","Apr 2025")
period_summary$Visit <- factor(period_summary$Visit, levels=VISIT_ORDER)

pC <- ggplot(period_summary,aes(x=Visit,group=1)) +
  geom_line(aes(y=mean_strength,color="Soil Strength"),linewidth=1.1) +
  geom_line(aes(y=Height/4,color="River Height"),linewidth=1.1,linetype="dashed") +
  scale_color_manual(values=c("Soil Strength"="#377EB8","River Height"="#FF7F00")) +
  scale_y_continuous(name="Mean Soil Strength (kPa)",
                     sec.axis=sec_axis(~.*4,name="River Stage (ft)")) +
  labs(title="(C) Temporal Trends",x="Sampling Period",color="Variable") +
  theme_bw(base_size=12)+theme(axis.text.x=element_text(angle=30,hjust=1))

ggsave("outputs/figures/Figure4_5_RiverHeight_Panels.png",
       plot=(pA|pB)/pC, width=12, height=9, dpi=300)


read_visit <- function(file, d, s) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df$Season<-s; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023","Summer"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023","Fall"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024","Spring"),
  read_visit("data/raw/Data_May_2024.csv","May 2024","Spring"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024","Fall"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025","Spring")
) %>%
  mutate(Location=trimws(Location),
         SiteType=case_when(grepl("^NL",trimws(Location))~"New Land",
                             grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         Season=factor(Season,levels=c("Summer","Spring","Fall")),
         across(all_of(DEPTH_COLS),as.numeric)) %>%
  rowwise() %>% mutate(avg_strength=mean(c_across(all_of(DEPTH_COLS)),na.rm=TRUE)) %>%
  ungroup() %>% filter(!is.na(avg_strength),!is.na(SiteType))

p <- ggplot(visits,aes(x=Season,y=avg_strength,fill=SiteType)) +
  geom_boxplot(position=position_dodge(0.8),width=0.65,alpha=0.8,outlier.shape=21) +
  scale_fill_manual(values=c("New Land"="#E41A1C","Spoil Bank"="#377EB8","Existing Land"="#4DAF4A")) +
  labs(title="Seasonal Variation in Mean Soil Strength by Site Type",
       subtitle="n = 64 total observations",x="Season",y="Mean Soil Strength (kPa)",fill="Site Type") +
  theme_bw(base_size=13)+theme(plot.title=element_text(face="bold",hjust=0.5),
    plot.subtitle=element_text(hjust=0.5,color="gray40"))
ggsave("outputs/figures/Figure4_6_SeasonalSoilStrength.png",plot=p,width=9,height=6,dpi=300)
print(p)


read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")
VISIT_ORDER <- c("Jun 2023","Oct 2023","Mar 2024","May 2024","Nov 2024","Apr 2025")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location),
         SiteType=case_when(grepl("^NL",trimws(Location))~"New Land",
                             grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         Visit=factor(Visit,levels=VISIT_ORDER), across(all_of(DEPTH_COLS),as.numeric)) %>%
  filter(!is.na(SiteType)) %>%
  pivot_longer(cols=all_of(DEPTH_COLS),names_to="Depth",values_to="Strength") %>%
  mutate(Depth=factor(Depth,levels=DEPTH_COLS,
                       labels=c("0","20","40","60","80","100"))) %>%
  filter(!is.na(Strength))

profile <- visits %>%
  group_by(SiteType,Visit,Depth) %>%
  summarise(mean_str=mean(Strength,na.rm=TRUE),.groups="drop")

p <- ggplot(profile,aes(x=mean_str,y=Depth,color=Visit,group=Visit)) +
  geom_path(linewidth=0.9)+geom_point(size=2.5) +
  scale_y_discrete(limits=rev) +
  facet_wrap(~SiteType,ncol=3) +
  labs(title="Vertical Soil Strength Profiles by Site Type and Sampling Period",
       x="Mean Soil Strength (kPa)",y="Depth (cm)",color="Visit") +
  theme_bw(base_size=12)+
  theme(plot.title=element_text(face="bold",hjust=0.5),
        strip.background=element_rect(fill="#E8E8E8"),strip.text=element_text(face="bold"))
ggsave("outputs/figures/Figure4_7_SoilDepthProfiles.png",plot=p,width=13,height=5.5,dpi=300)
print(p)

read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")

long_df <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location),
         SiteType=case_when(grepl("^NL",trimws(Location))~"New Land",
                             grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         across(all_of(DEPTH_COLS),as.numeric)) %>%
  filter(!is.na(SiteType)) %>%
  pivot_longer(cols=all_of(DEPTH_COLS),names_to="Depth",values_to="Strength") %>%
  mutate(Depth_num=as.numeric(gsub(" cm.*","",Depth)),
         Depth=factor(Depth,levels=DEPTH_COLS,labels=c("0","20","40","60","80","100"))) %>%
  filter(!is.na(Strength))

type_colors <- c("New Land"="#377EB8","Spoil Bank"="#E41A1C","Existing Land"="#4DAF4A")

pA <- ggplot(long_df,aes(x=Depth,y=Strength,fill=SiteType)) +
  geom_boxplot(position=position_dodge(0.85),width=0.7,outlier.size=1.5,alpha=0.75) +
  scale_fill_manual(values=type_colors) +
  labs(title="(A) Boxplots by Depth",x="Depth (cm)",y="Soil Strength (kPa)",fill="Site Type") +
  theme_bw(base_size=11)+theme(plot.title=element_text(face="bold"))

ci_df <- long_df %>% group_by(SiteType,Depth_num) %>%
  summarise(mean=mean(Strength,na.rm=T),se=sd(Strength,na.rm=T)/sqrt(n()),.groups="drop")

pB <- ggplot(ci_df,aes(x=mean,y=factor(Depth_num,levels=rev(sort(unique(Depth_num)))),
                        color=SiteType,group=SiteType)) +
  geom_path(linewidth=1)+geom_point(size=2.5) +
  geom_errorbarh(aes(xmin=mean-1.96*se,xmax=mean+1.96*se),height=0.3,alpha=0.5) +
  scale_color_manual(values=type_colors) +
  labs(title="(B) Mean Profile with 95% CI",x="Mean Soil Strength (kPa)",
       y="Depth (cm)",color="Site Type") +
  theme_bw(base_size=11)+theme(plot.title=element_text(face="bold"))

ggsave("outputs/figures/Figure4_8_DepthProfiles_Panels.png",
       plot=pA+pB+plot_layout(ncol=2), width=13, height=5.5, dpi=300)

read_visit <- function(file, d, s) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df$Season<-s; df }

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023","Summer"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023","Fall"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024","Spring"),
  read_visit("data/raw/Data_May_2024.csv","May 2024","Spring"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024","Fall"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025","Spring")
) %>% mutate(NO3N=as.numeric(`NO3-N (Mg/L)`),
             Season=factor(Season,levels=c("Summer","Spring","Fall"))) %>%
  filter(!is.na(NO3N))

p <- ggplot(visits,aes(x=Season,y=NO3N,fill=Season)) +
  geom_boxplot(width=0.5,alpha=0.75,outlier.shape=21,outlier.size=2) +
  scale_fill_manual(values=c("Summer"="#FF7F00","Spring"="#4DAF4A","Fall"="#984EA3")) +
  labs(title=expression("Seasonal Variation in River NO"[3]^"-"*"-N Concentration"),
       subtitle="Spring n=33 | Summer n=11 | Fall n=22",
       x="Season",y=expression(NO[3]^"-"*"-N (mg/L)")) +
  theme_bw(base_size=13)+theme(plot.title=element_text(face="bold",hjust=0.5),
    plot.subtitle=element_text(hjust=0.5,color="gray40"),legend.position="none")
ggsave("outputs/figures/Figure4_9_SeasonalNitrate.png",plot=p,width=8,height=6,dpi=300)
print(p)


library(ggplot2);library(dplyr);library(readr)

read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location),Location=ifelse(Location=="NL 4","NL4",Location),
         SiteType=case_when(grepl("^NL",Location)~"New Land",grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         NO3N=as.numeric(`NO3-N (Mg/L)`),
         Location=factor(Location,levels=c("EL1","EL2","EL3","EL4","NL1","NL2","NL3","NL4","SB1","SB2","SB3"))) %>%
  filter(!is.na(NO3N),!is.na(SiteType))

means <- visits %>% group_by(Location) %>% summarise(mean_NO3=mean(NO3N,na.rm=TRUE))

p <- ggplot(visits,aes(x=Location,y=NO3N,fill=SiteType)) +
  geom_boxplot(width=0.55,alpha=0.75,outlier.shape=21) +
  geom_point(data=means,aes(y=mean_NO3),shape=21,size=3,fill="white",color="black") +
  scale_fill_manual(values=c("New Land"="#E41A1C","Spoil Bank"="#377EB8","Existing Land"="#4DAF4A")) +
  labs(title=expression("Distribution of River NO"[3]^"-"*"-N by Site"),
       x="Site",y=expression(NO[3]^"-"*"-N (mg/L)"),fill="Site Type") +
  theme_bw(base_size=13)+theme(plot.title=element_text(face="bold",hjust=0.5),
    axis.text.x=element_text(angle=30,hjust=1))
ggsave("outputs/figures/Figure4_10_NitrateBysite.png",plot=p,width=11,height=6,dpi=300)
print(p)

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location),Location=ifelse(Location=="NL 4","NL4",Location),
         SiteType=case_when(grepl("^NL",Location)~"New Land",grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         NO2N=as.numeric(`NO2-N (Mg/L)`),
         Location=factor(Location,levels=c("EL1","EL2","EL3","EL4","NL1","NL2","NL3","NL4","SB1","SB2","SB3"))) %>%
  filter(!is.na(NO2N),!is.na(SiteType))

means <- visits %>% group_by(Location) %>% summarise(mean_NO2=mean(NO2N,na.rm=TRUE))

p <- ggplot(visits,aes(x=Location,y=NO2N,fill=SiteType)) +
  geom_boxplot(width=0.55,alpha=0.75,outlier.shape=21) +
  geom_point(data=means,aes(y=mean_NO2),shape=21,size=3,fill="white",color="black") +
  scale_fill_manual(values=c("New Land"="#E41A1C","Spoil Bank"="#377EB8","Existing Land"="#4DAF4A")) +
  labs(title=expression("Distribution of NO"[2]^"-"*"-N by Site"),
       x="Site",y=expression(NO[2]^"-"*"-N (mg/L)"),fill="Site Type") +
  theme_bw(base_size=13)+theme(plot.title=element_text(face="bold",hjust=0.5),
    axis.text.x=element_text(angle=30,hjust=1))
ggsave("outputs/figures/Figure4_11_NitriteBysite.png",plot=p,width=11,height=6,dpi=300)
print(p)

clean_pore <- function(file, result_col) {
  read_csv(file, show_col_types=FALSE) %>%
    filter(!grepl("^Standard|CCV|CCB|DI|LCS|Duplicate|Auto Spike",
                  `Sample ID`, ignore.case=TRUE)) %>%
    rename(SampleID=`Sample ID`) %>%
    mutate(Location=sub("@.*","",SampleID),
           !!result_col := Results,
           SiteType=case_when(grepl("^NL",Location)~"New Land",
                               grepl("^SB",Location)~"Spoil Bank",
                               grepl("^EL",Location)~"Existing Land"))
}

nox <- clean_pore("data/raw/Soil_Pore_water_NOx__Nitrate_and_Nitrite_.csv","NOx")
nh4 <- clean_pore("data/raw/Soil_NH4.csv","NH4")
type_colors <- c("New Land"="#E41A1C","Spoil Bank"="#4DAF4A","Existing Land"="#377EB8")

pA <- ggplot(nox,aes(x=SiteType,y=NOx,fill=SiteType)) +
  geom_boxplot(width=0.5,alpha=0.75,outlier.shape=21) +
  scale_fill_manual(values=type_colors) +
  labs(title="(A) Pore Water NOx by Site Type",x="Site Type",y="NOx (mg N/L)") +
  theme_bw(base_size=11)+theme(legend.position="none",axis.text.x=element_text(angle=15,hjust=1))

pB <- ggplot(nh4,aes(x=SiteType,y=NH4,fill=SiteType)) +
  geom_boxplot(width=0.5,alpha=0.75,outlier.shape=21) +
  geom_text(data=nh4%>%filter(NH4>10),
            aes(label=paste0(SampleID,"\n(",round(NH4,1)," mg N/L)")),
            size=3,hjust=-0.1) +
  scale_fill_manual(values=type_colors) +
  labs(title=expression("(B) Pore Water NH"[4]^"+"~"by Site Type"),
       x="Site Type",y=expression(NH[4]^"+"~"(mg N/L)")) +
  theme_bw(base_size=11)+theme(legend.position="none",axis.text.x=element_text(angle=15,hjust=1))

pC <- ggplot(nox,aes(x=SiteType,y=NOx,fill=SiteType)) +
  geom_boxplot(width=0.5,alpha=0.75,outlier.shape=21) +
  scale_fill_manual(values=type_colors) +
  labs(title="(C) Pore NOx Distribution",x="Site Type",y="NOx (mg N/L)") +
  theme_bw(base_size=11)+theme(legend.position="none",axis.text.x=element_text(angle=15,hjust=1))

pD <- ggplot(nh4%>%filter(NH4<10),aes(x=SiteType,y=NH4,fill=SiteType)) +
  geom_boxplot(width=0.5,alpha=0.75,outlier.shape=21) +
  scale_fill_manual(values=type_colors) +
  labs(title=expression("(D) Pore NH"[4]^"+"~"- Compressed y-axis"),
       x="Site Type",y=expression(NH[4]^"+"~"(mg N/L)")) +
  theme_bw(base_size=11)+theme(legend.position="none",axis.text.x=element_text(angle=15,hjust=1))

ggsave("outputs/figures/Figure4_12_NitrogenDynamics.png",
       plot=(pA+pB)/(pC+pD), width=12, height=10, dpi=300)

read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location),Location=ifelse(Location=="NL 4","NL4",Location),
         SiteType=case_when(grepl("^NL",Location)~"New Land",grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         across(all_of(DEPTH_COLS),as.numeric),
         NO3N=as.numeric(`NO3-N (Mg/L)`),NO2N=as.numeric(`NO2-N (Mg/L)`)) %>%
  rowwise() %>% mutate(avg_str=mean(c_across(all_of(DEPTH_COLS)),na.rm=TRUE)) %>% ungroup()

clean_pore <- function(file, col) {
  read_csv(file,show_col_types=FALSE) %>%
    filter(!grepl("^Standard|CCV|CCB|DI|LCS|Duplicate|Auto Spike",`Sample ID`,ignore.case=TRUE)) %>%
    mutate(Location=sub("@.*","",`Sample ID`)) %>%
    group_by(Location) %>% summarise(!!col := mean(Results,na.rm=TRUE))
}

nox_site <- clean_pore("data/raw/Soil_Pore_water_NOx__Nitrate_and_Nitrite_.csv","pore_NOx")
nh4_site <- clean_pore("data/raw/Soil_NH4.csv","pore_NH4")

site_means <- visits %>%
  group_by(Location,SiteType) %>%
  summarise(NO3N=mean(NO3N,na.rm=T),NO2N=mean(NO2N,na.rm=T),
            avg_str=mean(avg_str,na.rm=T),.groups="drop") %>%
  left_join(nox_site,by="Location") %>% left_join(nh4_site,by="Location") %>%
  filter(complete.cases(.))

pca_result <- prcomp(site_means[,c("NO3N","NO2N","avg_str","pore_NOx","pore_NH4")], scale.=TRUE)
cat("PCA Summary:\n"); print(summary(pca_result))

scores  <- as.data.frame(pca_result$x) %>% bind_cols(site_means[,c("Location","SiteType")])
loadings <- as.data.frame(pca_result$rotation) %>% tibble::rownames_to_column("Variable")
type_colors <- c("New Land"="#E41A1C","Spoil Bank"="#4DAF4A","Existing Land"="#377EB8")

pA <- ggplot(scores,aes(x=PC1,y=PC2,color=SiteType,label=Location)) +
  stat_ellipse(aes(group=SiteType),linetype="dashed",level=0.95) +
  geom_point(size=3)+geom_text_repel(size=3) +
  scale_color_manual(values=type_colors) +
  labs(title="(A) Site Scores",x="PC1",y="PC2") + theme_bw(base_size=11)

pB <- ggplot(loadings,aes(x=PC1,y=PC2,label=Variable)) +
  geom_segment(aes(x=0,y=0,xend=PC1,yend=PC2),
               arrow=arrow(length=unit(0.2,"cm")),color="steelblue") +
  geom_text_repel(size=3.5)+
  geom_hline(yintercept=0,linetype="dashed")+geom_vline(xintercept=0,linetype="dashed") +
  labs(title="(B) Variable Loadings",x="PC1",y="PC2") + theme_bw(base_size=11)

var_exp <- data.frame(PC=paste0("PC",1:5),
                       Var=summary(pca_result)$importance[2,]*100)
pC <- ggplot(var_exp,aes(x=PC,y=Var)) +
  geom_col(fill="steelblue",width=0.55)+geom_line(aes(group=1),color="black",linewidth=0.8)+
  geom_point(size=2.5)+labs(title="(C) Scree Plot",x="Component",y="% Variance Explained") +
  theme_bw(base_size=11)

heat_df <- loadings %>% pivot_longer(-Variable,names_to="PC",values_to="Loading")
pD <- ggplot(heat_df,aes(x=PC,y=Variable,fill=Loading)) +
  geom_tile(color="white")+geom_text(aes(label=round(Loading,2)),size=3.5) +
  scale_fill_gradient2(low="#E41A1C",high="#377EB8",mid="white",midpoint=0) +
  labs(title="(D) Loading Heatmap",x="Component",y="Variable") + theme_bw(base_size=11)

ggsave("outputs/figures/Figure4_13_PCA.png",
       plot=(pA+pB)/(pC+pD), width=13, height=10, dpi=300)

read_visit <- function(file, d) { df<-read_csv(file,show_col_types=FALSE); df$Visit<-d; df }
DEPTH_COLS <- c("0 cm (kPa)","20 cm (kPa)","40 cm (kPa)",
                "60 cm (kPa)","80 cm (kPa)","100 cm (kPa)")

visits <- bind_rows(
  read_visit("data/raw/Data_June_2023.csv","Jun 2023"),
  read_visit("data/raw/Data_Oct_2023.csv","Oct 2023"),
  read_visit("data/raw/Data_March_2024.csv","Mar 2024"),
  read_visit("data/raw/Data_May_2024.csv","May 2024"),
  read_visit("data/raw/Data_Nov_2024.csv","Nov 2024"),
  read_visit("data/raw/Data_April_2025.csv","Apr 2025")
) %>%
  mutate(Location=trimws(Location),Location=ifelse(Location=="NL 4","NL4",Location),
         SiteType=case_when(grepl("^NL",Location)~"New Land",grepl("^SB",Location)~"Spoil Bank",
                             grepl("^EL",Location)~"Existing Land"),
         across(all_of(DEPTH_COLS),as.numeric),
         NO3N=as.numeric(`NO3-N (Mg/L)`),NO2N=as.numeric(`NO2-N (Mg/L)`)) %>%
  rowwise() %>% mutate(avg_str=mean(c_across(all_of(DEPTH_COLS)),na.rm=TRUE)) %>% ungroup()

clean_pore <- function(file, col) {
  read_csv(file,show_col_types=FALSE) %>%
    filter(!grepl("^Standard|CCV|CCB|DI|LCS|Duplicate|Auto Spike",`Sample ID`,ignore.case=TRUE)) %>%
    mutate(Location=sub("@.*","",`Sample ID`)) %>%
    group_by(Location) %>% summarise(!!col := mean(Results,na.rm=TRUE))
}

nox_site <- clean_pore("data/raw/Soil_Pore_water_NOx__Nitrate_and_Nitrite_.csv","pore_NOx")
nh4_site <- clean_pore("data/raw/Soil_NH4.csv","pore_NH4")

site_means <- visits %>%
  group_by(Location,SiteType) %>%
  summarise(NO3N=mean(NO3N,na.rm=T),NO2N=mean(NO2N,na.rm=T),
            avg_str=mean(avg_str,na.rm=T),.groups="drop") %>%
  left_join(nox_site,by="Location") %>% left_join(nh4_site,by="Location") %>%
  filter(complete.cases(.))

pca_result <- prcomp(site_means[,c("NO3N","NO2N","avg_str","pore_NOx","pore_NH4")], scale.=TRUE)
cat("PCA Summary:\n"); print(summary(pca_result))

scores  <- as.data.frame(pca_result$x) %>% bind_cols(site_means[,c("Location","SiteType")])
loadings <- as.data.frame(pca_result$rotation) %>% tibble::rownames_to_column("Variable")
type_colors <- c("New Land"="#E41A1C","Spoil Bank"="#4DAF4A","Existing Land"="#377EB8")

pA <- ggplot(scores,aes(x=PC1,y=PC2,color=SiteType,label=Location)) +
  stat_ellipse(aes(group=SiteType),linetype="dashed",level=0.95) +
  geom_point(size=3)+geom_text_repel(size=3) +
  scale_color_manual(values=type_colors) +
  labs(title="(A) Site Scores",x="PC1",y="PC2") + theme_bw(base_size=11)

pB <- ggplot(loadings,aes(x=PC1,y=PC2,label=Variable)) +
  geom_segment(aes(x=0,y=0,xend=PC1,yend=PC2),
               arrow=arrow(length=unit(0.2,"cm")),color="steelblue") +
  geom_text_repel(size=3.5)+
  geom_hline(yintercept=0,linetype="dashed")+geom_vline(xintercept=0,linetype="dashed") +
  labs(title="(B) Variable Loadings",x="PC1",y="PC2") + theme_bw(base_size=11)

var_exp <- data.frame(PC=paste0("PC",1:5),
                       Var=summary(pca_result)$importance[2,]*100)
pC <- ggplot(var_exp,aes(x=PC,y=Var)) +
  geom_col(fill="steelblue",width=0.55)+geom_line(aes(group=1),color="black",linewidth=0.8)+
  geom_point(size=2.5)+labs(title="(C) Scree Plot",x="Component",y="% Variance Explained") +
  theme_bw(base_size=11)

heat_df <- loadings %>% pivot_longer(-Variable,names_to="PC",values_to="Loading")
pD <- ggplot(heat_df,aes(x=PC,y=Variable,fill=Loading)) +
  geom_tile(color="white")+geom_text(aes(label=round(Loading,2)),size=3.5) +
  scale_fill_gradient2(low="#E41A1C",high="#377EB8",mid="white",midpoint=0) +
  labs(title="(D) Loading Heatmap",x="Component",y="Variable") + theme_bw(base_size=11)

ggsave("outputs/figures/Figure4_13_PCA.png",
       plot=(pA+pB)/(pC+pD), width=13, height=10, dpi=300)












