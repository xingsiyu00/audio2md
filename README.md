# audio2md

任意音频文件转 Markdown 文本。一行命令，输入 MP3 / AAC / WAV / M4A / FLAC / OGG 等，输出带逐字时间戳的可读 Markdown。

## 支持的格式

ffmpeg 能解码的音频和视频均可：MP3、AAC、WAV、M4A、FLAC、OGG、MP4、MOV、MKV 等。
输入是视频时会丢弃画面仅提取音频轨。

## 原理

```
音频 → ffmpeg (16kHz mono WAV) → FunASR Chunked 转录 → 短语级 Markdown
```

- **静音边界分块**：长音频在停顿处自动切分为 ~60s 片段独立识别，消除逐字时间戳累积漂移
- **缓存**：转录结果缓存在 `.audio2md_cache/`，同一文件重复运行秒级返回
- **中文优化**：默认 `paraformer-zh` + `fsmn-vad` + `ct-punc`，也支持其他 FunASR 模型

## 环境要求

| 组件 | 安装方式 |
|------|---------|
| Python >= 3.10 | — |
| ffmpeg（需在 PATH 中） | `brew install ffmpeg` (macOS) / `apt install ffmpeg` (Linux) |
| FunASR + torch | `pip install -r requirements.txt` |

FunASR 模型（paraformer-zh 等）首次运行时从 ModelScope 自动下载，约 300–500 MB，只下载一次。

## 使用

```bash
# 基本用法：输入音频，输出同目录下的 .md 文件
python3 audio2md.py speech.mp3
python3 audio2md.py recording.aac
python3 audio2md.py interview.wav

# 指定输出路径
python3 audio2md.py speech.mp3 -o report.md

# 强制重新转录（忽略缓存）
python3 audio2md.py speech.mp3 --force

# 调整分块大小（长音频可加大以减少分段数，建议 60–120s）
python3 audio2md.py lecture.mp3 --chunk-duration 90

# 调整短语分段阈值（默认 0.5s 停顿即分段）
python3 audio2md.py speech.mp3 --silence-threshold 1.0

# 指定缓存目录
python3 audio2md.py speech.mp3 --cache-dir /tmp/transcripts
```

## 输出示例

生成的 Markdown 格式：

```markdown
# speech

转录时间: 2026-07-30 14:30:00
时长: 5m 12.3s
短语数: 87（分段阈值 ≥ 0.5s 停顿）

---

[0004.35-0004.80]  大家好我是今天的嘉宾
[0005.12-0006.50]  今天我们来聊聊深度学习在医疗领域的应用
[0007.00-0008.20]  这个话题其实从去年开始就非常热
```

## 输出文件

| 文件 | 说明 |
|------|------|
| `<name>.md` | 短语级 Markdown，人可读 |
| `.audio2md_cache/<name>.json` | 逐字级时间戳缓存，机器可读 |

## 参数速查

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `-o / --output` | `<name>.md` | 输出 Markdown 路径 |
| `--cache-dir` | `.audio2md_cache/` | 转录缓存目录 |
| `--chunk-duration` | 60 | 分块时长（秒） |
| `--silence-threshold` | 0.5 | 短语分段静音阈值（秒） |
| `--model` | `paraformer-zh` | FunASR 模型名 |
| `--force` | — | 忽略缓存重新转录 |

## 预期速度

Apple Silicon 上转录时间约为音频时长的 1/3 到 1/2。例如 60 分钟音频约需 20–30 分钟。Intel Mac 约 1:1。

## 常见问题

**首次运行很久没反应？**

FunASR 模型首次运行时从 ModelScope 自动下载（约 300–500 MB），下载进度不会逐行打印。等待几分钟即可，后续运行不再下载。

**转录结果有错字？**

`paraformer-zh` 是通用中文模型。口音较重、专业术语密集、背景噪音大的场景准确率会下降。可以尝试其他 FunASR 模型（`--model`），或用 Whisper 替换 `AutoModel` 调用。

**视频文件也可以吗？**

可以。脚本内部通过 ffmpeg `-vn` 丢弃视频流，仅处理音频轨。

**缓存如何清理？**

删除 `.audio2md_cache/` 目录即可清空全部缓存；加 `--force` 跳过单个文件的缓存。

**想导出纯文本（不含时间戳）？**

缓存 JSON 内含完整逐字结果，一行 Python 即可拼接纯文本：

```bash
python3 -c "
import json
data = json.load(open('.audio2md_cache/speech.json'))
text = ''.join(w['text'] for w in data['words'] if w.get('type') == 'word')
print(text)
"
```
