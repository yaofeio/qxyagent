# -*- coding: utf-8 -*-
"""
全领域知识问答 —— DeepSeek API 客户端 + 祁连藏羊本地知识库兜底
=========================================================
配置优先级：环境变量 DEEPSEEK_API_KEY > 本地配置文件 configs/deepseek.json
未配置 API 时自动使用本地知识库（青海省祁连藏羊）回答。
"""
import json
import os
from pathlib import Path

import requests

import config as C

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "deepseek.json"

# 本地知识库
LOCAL_KB = {
    "藏羊": "青海祁连藏羊是高原型藏系绵羊，主产于青海省海北州祁连县，海拔2800-4000米。"
            "特征：耐寒、耐粗饲、善行走觅食；毛被白色或带花斑；肉质细嫩、膻味轻。"
            "饲养以高寒草甸放牧为主，冬春枯草期需补饲青干草、燕麦草与少量精料。",
    "祁连": "祁连藏羊养殖区位于青海省海北州祁连县，高寒草甸草场为主。管理要点："
            "①夏秋高山、冬春谷地季节性转场；②冬季补饲保膘，妊娠后期加料；"
            "③羔羊早吃初乳、注意防冻；④定期防疫驱虫。",
    "补饲": "祁连藏羊冬季补饲：①青干草/燕麦青贮自由采食；②妊娠后期母羊每日补精料"
            "200-300g（玉米+豆粕+麸皮）；③补矿物质舔砖与维生素；④供温水防结冰。",
    "疾病": "高寒牧区重点防控：羊痘、口蹄疫、小反刍兽疫按程序免疫；每季度体内外驱虫；"
            "注意羔羊痢疾与肺炎；发现发热、腹泻、呼吸困难及时隔离，防重于治。",
    "繁殖": "藏羊多为季节性发情（秋季为主），发情周期约17天，发情持续24-36小时，"
            "发情后12-24小时配种为宜；妊娠期约150天，产前做好接羔与羔羊保暖。",
    "品种": "本平台主数据品种为青海祁连藏羊（高原肉用）。其他常见品种：湖羊（多胎肉用）、"
            "小尾寒羊（多胎）、杜泊羊（肉用）、萨能奶山羊（奶用）。",
    "饲喂": "饲喂原则：以高寒草甸青干草、燕麦青贮等粗饲料为主，精料（玉米、豆粕、麸皮）"
            "为辅，日粮粗蛋白12-16%，按空怀/妊娠/哺乳阶段调整。",
    "产奶": "藏羊产奶量不高但乳脂率高（约6-8%）。提高产奶：保证优质粗饲料、按产量调精料、"
            "供清洁温水、定期检测乳成分。",
    "羔羊痢疾": "羔羊痢疾多发于出生后7天内，表现为剧烈腹泻、黄绿或带血稀粪、快速脱水。"
                "防治：①母羊产前接种三联四防疫苗；②羔羊出生2小时内吃足初乳；③圈舍保温干燥、"
                "脐带消毒；④病羔隔离并口服补液盐，用药遵医嘱；⑤病死羔羊无害化处理。",
    "羊痘": "羊痘由羊痘病毒引起，先发热，随后在无毛或少毛部位出现痘疹、结痂。"
            "防控：每年春季接种羊痘弱毒疫苗；病羊隔离，圈舍与用具严格消毒；"
            "局部用碘伏处理，继发感染时遵医嘱用抗生素。",
    "口蹄疫": "口蹄疫属一类动物疫病，表现为高热、流涎，口腔黏膜及蹄部出现水疱、跛行。"
              "发现疑似病羊应立即隔离并报告当地动物疫病防控机构，严禁自行治疗、转运或销售；"
              "按防疫要求封锁、扑杀和无害化处理。平时按程序免疫并严格消毒。",
    "小反刍兽疫": "小反刍兽疫（羊瘟）属一类动物疫病，表现为高热、口腔溃疡、腹泻和肺炎，"
                  "传播快、死亡率高。发现疑似病例必须立即上报，按政府防疫要求处置；"
                  "平时按程序接种疫苗，严禁从疫区引羊。",
    "肺炎": "羊肺炎冬春高发，羔羊和老弱羊多见，表现为咳嗽、发热、呼吸急促。"
            "防治：①保温防风但保持通风；②避免长途运输和拥挤；③病羊隔离，遵医嘱用药；"
            "④羔羊及时吃初乳增强抵抗力。",
    "瘤胃臌气": "瘤胃臌气表现为左侧腹部迅速膨大、叩诊鼓音、呼吸急促。急救：立即停喂精料和"
                "易发酵青草，驱赶缓慢运动，插入胃管排气；严重时瘤胃穿刺放气必须由兽医操作。",
    "腹泻": "羊腹泻先补液防脱水，再辨病因：羔羊痢疾或大肠杆菌需保温、初乳并遵医嘱用抗生素；"
            "球虫用抗球虫药；饲料突变或霉变需调整日粮；寄生虫则驱虫。粪便带血或脱水严重时尽快请兽医。",
    "乳房炎": "乳房炎表现为乳房红肿热痛、乳汁异常，多与挤奶卫生和垫料潮湿有关。"
              "处理：增加挤奶次数挤净乳汁，热敷按摩，遵医嘱用抗生素并遵守弃奶期；改善圈舍卫生。",
    "产后瘫痪": "产后瘫痪多发生在产后1-3天，因低血钙引起，表现为卧地不起、头颈后弯、体温下降。"
                "处理：立即请兽医静脉补钙（葡萄糖酸钙），产前控制钙磷比例、避免过度肥胖。",
    "驱虫": "驱虫建议春秋各一次，伊维菌素与阿苯达唑轮换，避免长期单一用药；"
            "剪毛后7-10天药浴防疥螨；粪便无害化处理。孕羊和羔羊用药需按说明减量或遵医嘱。",
    "疫苗": "免疫程序（按当地疫病情况和兽医建议调整）：①羊三联四防——春秋各一次；"
            "②羊痘——每年春季；③口蹄疫、小反刍兽疫——按政府强制免疫要求；④布病——按当地规定。"
            "做好免疫记录，疫苗冷藏保存。",
    "防疫": "羊场防疫：①按程序接种三联四防、羊痘、口蹄疫、小反刍兽疫等疫苗；②春秋各驱虫一次；"
            "③圈舍定期消毒、门口设消毒池；④新引进羊隔离观察30天；⑤病死羊无害化处理。",
    "接羔": "接羔要点：①产前1周把母羊转入干燥避风产房，备好碘伏、毛巾、保温灯；"
            "②羔羊出生后立即擦净口鼻黏液，2小时内吃足初乳；③脐带用碘伏消毒；"
            "④弱羔及时保温、辅助哺乳；⑤产房保持安静，避免惊群。",
    "妊娠": "妊娠母羊管理：妊娠期约150天，前3个月常规饲养，后2个月每日补精料0.2-0.3kg；"
            "避免拥挤、滑倒和剧烈驱赶；临产前1周进产房；用药和疫苗需遵医嘱。",
    "断奶": "羔羊断奶建议2-3月龄、体重达标后进行，逐步断奶：先减少哺乳次数、增加优质干草和开口料；"
            "断奶后原圈饲养，避免同时换料换圈；断奶前后补充电解多维减少应激。",
    "育肥": "肉羊育肥分阶段进行，先驱虫健胃，再逐步提高精料比例（后期可占60-70%）；"
            "保证优质干草和清洁饮水，注意钙磷和缓冲剂；育肥后期减少运动，定期称重评估增重。",
    "保暖": "冬季保暖：堵塞贼风、加厚垫草、保持圈舍干燥；饮水用温水，避免冰水；"
            "适当增加能量饲料并保证优质干草；羔羊舍温度尽量保持在10℃以上，夜间加强巡查。",
    "青贮": "青贮饲料制作要点：原料含水量65-70%，切碎压实、密封厌氧发酵；开窖后连续取用，"
            "防止二次发酵；霉变、发热、有异味的青贮禁止饲喂。饲喂时由少到多，搭配干草。",
    "应激": "减少应激：转场、运输、断奶、剪毛、免疫前后补充电解多维和维生素；"
            "操作动作轻缓，避免惊吓和拥挤；饲料和圈舍变化要逐步过渡，一般需要7-10天适应期。",
    "成活率": "提高羔羊成活率的关键：①母羊妊娠后期和哺乳期营养充足；②羔羊出生后2小时内吃足初乳；"
              "③产房保温干燥、脐带消毒；④及时补硒、补铁和开口料；⑤减少应激，做好腹泻和肺炎防控。",
}

DEFAULT_REPLY = ("这个问题暂未命中本地知识库条目。建议从饲养管理标准化入手，结合祁连高寒牧区"
                 "资源条件制定生产方案；也可以在系统设置中配置 DeepSeek API 获取更详细的回答。"
                 "如需精准诊断，请提供羊只日龄、症状和体温等信息。")


def load_api_config():
    """读取 API 配置"""
    cfg = {"api_key": os.environ.get("DEEPSEEK_API_KEY", ""),
           "base_url": C.DEEPSEEK_BASE_URL, "model": C.DEEPSEEK_MODEL,
           "system_prompt": C.DEEPSEEK_SYSTEM_PROMPT}
    if _CONFIG_PATH.exists():
        try:
            with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            cfg["api_key"] = saved.get("api_key") or cfg["api_key"]
            cfg["base_url"] = saved.get("base_url", cfg["base_url"])
            cfg["model"] = saved.get("model", cfg["model"])
            cfg["system_prompt"] = saved.get("system_prompt") or cfg["system_prompt"]
        except (json.JSONDecodeError, OSError):
            pass
    return cfg


def save_api_config(api_key, base_url=None, model=None, system_prompt=None):
    """保存 API 配置到本地（前端设置面板等价功能）"""
    _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    cfg = load_api_config()
    cfg.update({"api_key": api_key,
                "base_url": base_url or cfg["base_url"],
                "model": model or cfg["model"],
                "system_prompt": system_prompt or cfg["system_prompt"]})
    with open(_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
    return cfg


def is_connected():
    return bool(load_api_config()["api_key"])


def test_connection(cfg=None):
    """测试 DeepSeek 连接，返回 (ok, message)"""
    cfg = cfg or load_api_config()
    if not cfg["api_key"]:
        return False, "未配置 API Key"
    try:
        reply = call_deepseek("请回复『连接成功』四个字。", cfg=cfg, max_tokens=20, timeout=20)
        return True, "连接成功，模型回复：" + reply[:40]
    except Exception as e:  # noqa: BLE001
        return False, "连接失败：" + str(e)


def call_deepseek(question, cfg=None, max_tokens=1024, timeout=None, history=None):
    """调用 DeepSeek OpenAI 兼容接口，可携带最近几轮对话作为上下文"""
    cfg = cfg or load_api_config()
    url = cfg["base_url"].rstrip("/") + "/v1/chat/completions"
    messages = [{"role": "system",
                 "content": cfg.get("system_prompt") or C.DEEPSEEK_SYSTEM_PROMPT}]
    for m in (history or [])[-6:]:
        role = m.get("role")
        content = (m.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:800]})
    messages.append({"role": "user", "content": question})
    resp = requests.post(
        url,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + cfg["api_key"]},
        json={
            "model": cfg["model"],
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.6,
        },
        timeout=timeout or C.DEEPSEEK_TIMEOUT,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def local_answer(question):
    """本地知识库检索回答（标注数据来源）"""
    for kw, ans in LOCAL_KB.items():
        if kw in question:
            return ans
    return DEFAULT_REPLY


def ask(question, history=None):
    """统一问答入口：有 API 用 DeepSeek，否则本地知识库。
    返回 dict：{source, answer}"""
    cfg = load_api_config()
    if cfg["api_key"]:
        try:
            return {"source": "DeepSeek(" + cfg["model"] + ")｜知识域：青海省祁连藏羊",
                    "answer": call_deepseek(question, cfg=cfg, history=history)}
        except Exception as e:  # noqa: BLE001
            return {"source": "本地知识库（API调用失败，已降级）",
                    "answer": local_answer(question) + "\n[API错误] " + str(e)}
    return {"source": "本地知识库",
            "answer": local_answer(question)}
