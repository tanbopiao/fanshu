# fanshu
Reserved name placeholder

---

## 范数（fanshu）

> 度有长短，量有分寸

向量度量工具：L1/L2/Linf/Lp 范数、余弦相似度、min-max 与 z-score 归一化，纯标准库实现。

零第三方依赖，纯 Python 标准库实现。

## 安装

```bash
pip install -e .
```

## 命令行

```bash
python -m fanshu norm 3 4          # -> 5.0 (L2)
python -m fanshu cosine 1,0 0,1    # -> 0.0
```

## 库用法

```python
from fanshu.core import l2, cosine, zscore

l2([3, 4])            # 5.0
cosine([1, 0], [0, 1])  # 0.0
```

## 测试

```bash
python -m pytest tests/ -q
# 或
python -m unittest discover -s tests -v
```
