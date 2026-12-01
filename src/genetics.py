# -*- coding: utf-8 -*-
"""
白藏羊候选基因位点知识库与标记辅助育种评分
=========================================================
用途：在表型选择指数之外，引入国内外已发表文献报道的藏羊/绵羊候选基因位点，
      与 10 项表型数据联合给出综合育种排序（表型 + 基因型）。

重要声明
--------
1. 下列位点的“有利基因型/方向”来自文献报道，其中仅 KAP 家族与 GDF9 位点在
   高原型/藏系绵羊群体中给出了明确的基因型均值比较；其余位点（KRTAP24-1、
   MyoG、MSTN、FGF5、全基因组 GWAS 候选区）方向或效应量尚未在本群体估计，
   故只作为“证据位点”展示，不参与数值打分。
2. 本项目未对 152 只白藏羊做过基因型检测，因此基因型必须由用户按实验室检测
   报告录入；未录入时不做任何基因调整，界面会明确标注“未提供基因型”。
3. 本评分为标记辅助选择（MAS）排序分，不是 BLUP/ssGBLUP 遗传评估值；
   要得到真正的基因组育种值（GEBV），需在本群体实测基因型并估计标记效应。

文献来源（逐条对应 LOCI 中的 source 字段）
----------------------------------------
[1] Li X, Han B, Tian D, et al. Revealing the genetic basis of coat color in
    Tibetan sheep through selective sweep and transcriptomic analyses.
    Front Vet Sci. 2025;12:1711294. doi:10.3389/fvets.2025.1711294
[2] Zhao H, Ma S, Sun W, Lu Y, Jin X. Association of KRTAP24-1 Gene
    Polymorphisms with Wool Traits in Tibetan Sheep (Ovis aries).
    Animals (Basel). 2026;16(13):2111. doi:10.3390/ani16132111
[3] 王志有. 藏系绵羊KAP基因与部分经济性状的遗传相关性研究[D].
    西北农林科技大学, 2008.（高原型/欧拉型/乔科型藏系绵羊 254 只）
[4] Guo H, Ma S, Jin X, Ma Y, Sun W. Establishment of a SNP Detection Method
    for the GDF9 Gene in Plateau-type Tibetan Sheep based on PCR-SSCP
    Technology. Indian J Anim Res. 2026. doi:10.18805/IJAR.BF-2148
[5] Tian D, Han B, Li X, Pei Q, Zhou B, Zhao K. Whole-genome resequencing to
    investigate the genetic diversity and the molecular basis underlying key
    economic traits in indigenous sheep breeds adapted to hypoxic environments.
    Front Vet Sci. 2025;12:1605252. doi:10.3389/fvets.2025.1605252
[6] Sun Y, Han Y. Genetic Polymorphisms of Myogenin Gene and Their
    Associations with Growth Traits in the Chinese Tibetan Sheep.
    Kafkas Univ Vet Fak Derg. 2017;23(2):253-258. doi:10.9775/kvfd.2016.16371
[7] Zhao K, Li X, et al. Genetic Variations of MSTN and Callipyge in Tibetan
    Sheep: Implications for Early Growth Traits. Genes. 2024;15:70921.
    doi:10.3390/genes15070921
[8] Hu R, Fan ZY, Wang BY, et al. Generation of FGF5 knockout sheep via the
    CRISPR/Cas9 system. J Anim Sci. 2017;95:2019-2024. doi:10.2527/jas2017.1503
[9] Li X, et al. Whole-genome resequencing to investigate the genetic diversity
    and mechanisms of plateau adaptation in Tibetan sheep.
    J Anim Sci Biotechnol. 2024. doi:10.1186/s40104-024-01125-1
[10] 余道宁, 王佟, 铁中华, 等. 基于全基因组重测序对祁连白藏羊类群的群体结构分析.
     中国草食动物科学. 2023(6):12-16.
[11] 青海省畜禽品种志和图谱编辑委员会. 青海省畜禽品种志. 1983.
[12] 祁连县人民政府. 祁连羊：科技守护“基因密码” 产业织就振兴之路. 2026-01-04.
"""
import numpy as np

# 各亚评分在基因组综合分中的权重
CATEGORY_WEIGHTS = {"production": 0.65, "coat": 0.25, "reproduction": 0.10}

# 基因综合分对表型指数的调整幅度（±2.5 个指数点，约 0.2 个表型标准差）
GENOMIC_WEIGHT = 5.0

LOCI = [
    # ---------- 毛用性状（高原型藏系绵羊中有明确基因型均值比较） ----------
    {
        "id": "KAP3.2",
        "gene": "KRTAP3-2 (KAP3.2)",
        "variant": "CDS 271 bp C→T（同义突变）",
        "trait": "毛辫长/毛长、产毛量",
        "category": "production",
        "weight": 0.40,
        "genotypes": {"AA": 1.0, "AB": 0.6, "BB": 0.2},
        "favorable": "AA",
        "direction": "高原型藏系绵羊 AA 基因型毛长显著高于 BB（P<0.05），产毛量 AA 高于 AB",
        "evidence": "高原型藏系绵羊群体关联分析（254 只）",
        "source": "王志有, 西北农林科技大学硕士学位论文, 2008",
        "info_only": False,
    },
    {
        "id": "KAP6.1",
        "gene": "KRTAP6-1 (KAP6.1)",
        "variant": "部分序列多态（PCR-SSCP）",
        "trait": "毛辫长/毛长",
        "category": "production",
        "weight": 0.25,
        "genotypes": {"AA": 1.0, "AB": 0.6, "BB": 0.2},
        "favorable": "AA",
        "direction": "高原型藏系绵羊 AA 基因型毛长显著高于 AB（P<0.05）",
        "evidence": "高原型藏系绵羊群体关联分析（254 只）",
        "source": "王志有, 西北农林科技大学硕士学位论文, 2008",
        "info_only": False,
    },
    {
        "id": "KAP7",
        "gene": "KRTAP7 (KAP7)",
        "variant": "5'调控区 102 bp T→C",
        "trait": "体重",
        "category": "production",
        "weight": 0.20,
        "genotypes": {"AA": 0.2, "AB": 0.6, "BB": 1.0},
        "favorable": "BB",
        "direction": "高原型、乔科型藏系绵羊 BB 基因型体重最小二乘均值显著高于 AA/AB（P<0.01）",
        "evidence": "高原型藏系绵羊群体关联分析（254 只）",
        "source": "王志有, 西北农林科技大学硕士学位论文, 2008",
        "info_only": False,
    },
    {
        "id": "KAP8",
        "gene": "KRTAP8 (KAP8)",
        "variant": "外显子 1122 bp T→C（同义突变）",
        "trait": "产毛量",
        "category": "production",
        "weight": 0.15,
        "genotypes": {"AA": 0.4, "AB": 1.0, "BB": 0.3},
        "favorable": "AB",
        "direction": "高原型藏系绵羊 AB 基因型产毛量显著高于 AA/BB（P<0.05，杂合优势）",
        "evidence": "高原型藏系绵羊群体关联分析（254 只）",
        "source": "王志有, 西北农林科技大学硕士学位论文, 2008",
        "info_only": False,
    },
    # ---------- 毛色纯度（白藏羊选育核心要求） ----------
    {
        "id": "MC1R_1",
        "gene": "MC1R",
        "variant": "rs3508196008",
        "trait": "毛色（白/黑）",
        "category": "coat",
        "weight": 0.50,
        "genotypes": {"野生型纯合": 1.0, "杂合": 0.5, "突变纯合": 0.0},
        "favorable": "野生型纯合",
        "direction": "两个位点杂合或突变纯合个体表现为黑色被毛；野生型为白色",
        "evidence": "藏羊全基因组测序 + 转录组 + Sanger 验证（白色高原型 vs 贵南黑藏羊）",
        "source": "Li X, et al. Front Vet Sci. 2025;12:1711294",
        "info_only": False,
    },
    {
        "id": "MC1R_2",
        "gene": "MC1R",
        "variant": "rs409651063",
        "trait": "毛色（白/黑）",
        "category": "coat",
        "weight": 0.50,
        "genotypes": {"野生型纯合": 1.0, "杂合": 0.5, "突变纯合": 0.0},
        "favorable": "野生型纯合",
        "direction": "两个位点杂合或突变纯合个体表现为黑色被毛；野生型为白色",
        "evidence": "藏羊全基因组测序 + 转录组 + Sanger 验证（白色高原型 vs 贵南黑藏羊）",
        "source": "Li X, et al. Front Vet Sci. 2025;12:1711294",
        "info_only": False,
    },
    # ---------- 繁殖性状（单列，不进入 10 项表型指数） ----------
    {
        "id": "GDF9",
        "gene": "GDF9",
        "variant": "c.1111G>A（外显子 2）",
        "trait": "产羔数",
        "category": "reproduction",
        "weight": 1.00,
        "genotypes": {"AA": 0.82, "AB": 1.0},
        "favorable": "AB",
        "direction": "高原型藏羊 AB 型母羊平均产羔数 1.85±0.18，显著高于 AA 型 1.52±0.15（P=0.035）",
        "evidence": "高原型藏羊 200 只 PCR-SSCP 分型与产羔数关联",
        "source": "Guo H, et al. Indian J Anim Res. 2026. doi:10.18805/IJAR.BF-2148",
        "info_only": False,
    },
    # ---------- 证据位点：方向/效应量未在本群体校准，仅展示 ----------
    {
        "id": "KRTAP24_1_191",
        "gene": "KRTAP24-1",
        "variant": "c.191C>T (p.L64P)",
        "trait": "平均纤维长度、单纤维强力、净毛率",
        "category": "production",
        "weight": 0.0,
        "genotypes": {"CC": 0.5, "CT": 0.5, "TT": 0.5},
        "favorable": "待群体校准",
        "direction": "与平均纤维长度、单纤维强力、净毛率显著关联（方向需按本群体估计）",
        "evidence": "277 只藏羊 LMM+GRM 关联分析",
        "source": "Zhao H, et al. Animals. 2026;16(13):2111",
        "info_only": True,
    },
    {
        "id": "KRTAP24_1_656",
        "gene": "KRTAP24-1",
        "variant": "c.656C>T (p.A219V)",
        "trait": "毛辫长度（lock length）、净毛率",
        "category": "production",
        "weight": 0.0,
        "genotypes": {"CC": 0.5, "CT": 0.5, "TT": 0.5},
        "favorable": "待群体校准",
        "direction": "与毛辫长度、净毛率显著关联（方向需按本群体估计）",
        "evidence": "277 只藏羊 LMM+GRM 关联分析",
        "source": "Zhao H, et al. Animals. 2026;16(13):2111",
        "info_only": True,
    },
    {
        "id": "MyoG",
        "gene": "MyoG（肌细胞生成素）",
        "variant": "C109A (p.Gly37Arg)、C183T、A1403C",
        "trait": "体重、体高、体斜长、胸围",
        "category": "production",
        "weight": 0.0,
        "genotypes": {"CC": 0.5, "CA": 0.5, "AA": 0.5},
        "favorable": "待群体校准",
        "direction": "3 个位点与藏羊生长性状显著相关（P<0.01 或 P<0.05），方向需按本群体估计",
        "evidence": "632 只中国藏羊（黑藏羊/高原型/欧拉型）单标记关联",
        "source": "Sun Y, Han Y. Kafkas Univ Vet Fak Derg. 2017;23(2):253-258",
        "info_only": True,
    },
    {
        "id": "MSTN",
        "gene": "MSTN（肌肉生长抑制素）",
        "variant": "编码区/调控区多态",
        "trait": "初生重、体斜长、胸宽、胸围、管围（2 月龄）",
        "category": "production",
        "weight": 0.0,
        "genotypes": {"野生型": 0.5, "杂合": 0.5, "突变": 0.5},
        "favorable": "待群体校准",
        "direction": "MSTN 基因型与藏羊早期生长性状显著关联，方向需按本群体估计",
        "evidence": "藏羊 MSTN/Callipyge 变异与早期生长性状关联",
        "source": "Zhao K, et al. Genes. 2024;15:921",
        "info_only": True,
    },
    {
        "id": "FGF5",
        "gene": "FGF5",
        "variant": "功能缺失突变（CRISPR/Cas9 验证）",
        "trait": "羊毛长度",
        "category": "production",
        "weight": 0.0,
        "genotypes": {"野生型": 0.5, "杂合": 0.5, "突变": 0.5},
        "favorable": "待群体校准",
        "direction": "FGF5 功能缺失显著延长羊毛长度（机制证据；藏羊群体自然变异频率低）",
        "evidence": "CRISPR/Cas9 敲除绵羊功能验证",
        "source": "Hu R, et al. J Anim Sci. 2017;95:2019-2024",
        "info_only": True,
    },
]


def panel():
    """返回可录入的位点清单（去掉内部权重细节，供前端渲染）。"""
    out = []
    for l in LOCI:
        out.append({
            "id": l["id"], "gene": l["gene"], "variant": l["variant"],
            "trait": l["trait"], "category": l["category"],
            "genotypes": list(l["genotypes"].keys()),
            "favorable": l["favorable"], "direction": l["direction"],
            "source": l["source"], "info_only": l["info_only"],
        })
    return out


def score(genotypes):
    """根据用户录入的基因型计算标记辅助评分。

    genotypes: {locus_id: genotype_str}，缺失位点自动跳过。
    返回 dict：genomic_score(0~1 或 None)、combined_adjustment、各亚评分、提示与明细。
    """
    given = {k: v for k, v in (genotypes or {}).items() if v}
    if not given:
        return {
            "provided": False, "n_provided": 0, "genomic_score": None,
            "adjustment": 0.0, "components": {}, "warnings": [],
            "details": [],
            "note": "未提供基因型，综合指数仅由表型决定。",
        }

    comps, details, warnings = {}, [], []
    for cat in CATEGORY_WEIGHTS:
        num, den = 0.0, 0.0
        for l in LOCI:
            if l["category"] != cat or l["info_only"]:
                continue
            g = given.get(l["id"])
            if not g:
                continue
            merit = l["genotypes"].get(g)
            if merit is None:
                warnings.append(f"{l['id']}（{l['gene']}）基因型“{g}”不在已知分型范围内，已忽略")
                continue
            num += l["weight"] * merit
            den += l["weight"]
            details.append({
                "id": l["id"], "gene": l["gene"], "variant": l["variant"],
                "trait": l["trait"], "genotype": g, "merit": round(merit, 3),
                "favorable": l["favorable"], "source": l["source"],
                "info_only": l["info_only"],
            })
        # 只录入证据位点（权重 0）时，该亚评分不产生数值
        comps[cat] = round(num / den, 3) if den > 0 else None

    # 仅在产生数值的亚评分之间重新归一化
    valid = {k: v for k, v in comps.items() if v is not None}
    if not valid:
        return {
            "provided": True, "n_provided": len(given), "genomic_score": None,
            "adjustment": 0.0, "components": comps, "warnings": warnings,
            "details": details,
            "note": "所录入位点均为证据位点（效应方向未在本群体校准），不参与数值打分。",
        }
    wsum = sum(CATEGORY_WEIGHTS[k] for k in valid)
    gscore = sum(CATEGORY_WEIGHTS[k] * v for k, v in valid.items()) / (wsum + 1e-12)
    adj = round(GENOMIC_WEIGHT * (gscore - 0.5), 2)

    # 毛色纯度提示
    if comps.get("coat") is not None and comps["coat"] < 1.0:
        warnings.append("MC1R 位点检出突变等位基因：不符合白藏羊白色被毛选育要求，建议不作为核心留种。")
    if comps.get("reproduction") is not None and given.get("GDF9") == "AB":
        warnings.append("GDF9 c.1111G>A 为 AB 型：文献报道产羔数较高，可优先作为多胎选配母本。")

    return {
        "provided": True, "n_provided": len(given), "genomic_score": round(gscore, 3),
        "adjustment": adj, "components": comps, "warnings": warnings,
        "details": details,
        "note": "标记辅助选择排序分，基于文献方向做定性标定；非 BLUP/GEBV 遗传评估值。",
    }


def literature():
    """返回文献来源清单（前端“依据”弹层展示）。"""
    return [
        {"id": "ref1", "cite": "Li X, et al. Front Vet Sci. 2025;12:1711294",
         "title": "藏羊毛色遗传基础（MC1R/MITF/KIT，全基因组+转录组+Sanger）",
         "url": "https://doi.org/10.3389/fvets.2025.1711294"},
        {"id": "ref2", "cite": "Zhao H, et al. Animals. 2026;16(13):2111",
         "title": "KRTAP24-1 多态与藏羊毛用性状（277 只，LMM+GRM）",
         "url": "https://doi.org/10.3390/ani16132111"},
        {"id": "ref3", "cite": "王志有. 西北农林科技大学硕士学位论文, 2008",
         "title": "藏系绵羊 KAP 基因与体重/毛长/产毛量关联（254 只）",
         "url": ""},
        {"id": "ref4", "cite": "Guo H, et al. Indian J Anim Res. 2026",
         "title": "高原型藏羊 GDF9 c.1111G>A 与产羔数关联（200 只）",
         "url": "https://doi.org/10.18805/IJAR.BF-2148"},
        {"id": "ref5", "cite": "Tian D, et al. Front Vet Sci. 2025;12:1605252",
         "title": "藏羊全基因组重测序：体尺、毛用性状 GWAS 候选基因",
         "url": "https://doi.org/10.3389/fvets.2025.1605252"},
        {"id": "ref6", "cite": "Sun Y, Han Y. Kafkas Univ Vet Fak Derg. 2017;23(2):253-258",
         "title": "MyoG 多态与中国藏羊生长性状关联（632 只）",
         "url": "https://doi.org/10.9775/kvfd.2016.16371"},
        {"id": "ref7", "cite": "Zhao K, et al. Genes. 2024;15:921",
         "title": "MSTN/Callipyge 变异与藏羊早期生长性状",
         "url": "https://doi.org/10.3390/genes15070921"},
        {"id": "ref8", "cite": "Hu R, et al. J Anim Sci. 2017;95:2019-2024",
         "title": "FGF5 敲除绵羊羊毛长度延长的功能验证",
         "url": "https://doi.org/10.2527/jas2017.1503"},
        {"id": "ref9", "cite": "Li X, et al. J Anim Sci Biotechnol. 2024",
         "title": "青海 6 个藏羊品种全基因组重测序与高原适应",
         "url": "https://doi.org/10.1186/s40104-024-01125-1"},
        {"id": "ref10", "cite": "余道宁, 等. 中国草食动物科学. 2023(6):12-16",
         "title": "基于全基因组重测序的祁连白藏羊群体结构分析",
         "url": ""},
        {"id": "ref11", "cite": "青海省畜禽品种志和图谱编辑委员会. 青海省畜禽品种志. 1983",
         "title": "青海藏羊（高原型）毛辫结构与“西宁毛”品种特性",
         "url": ""},
        {"id": "ref12", "cite": "祁连县人民政府. 2026-01-04",
         "title": "祁连羊国家畜禽遗传资源审定与多胎基因检测选育实践",
         "url": "https://www.qilian.gov.cn/xwzx/jrql/3629261.html"},
    ]
