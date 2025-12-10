# 数据准备详细指南

本指南详细说明如何下载和准备IU X-Ray数据集。

## 需要下载的文件

根据 https://openi.nlm.nih.gov/faq 页面，对于**图像到文本生成**项目，您需要下载：

### 1. PNG图像文件（必需）

- **下载位置**: 在FAQ页面的"Chest X-ray images in Open-i"部分，点击"PNG images"链接
- **内容**: 所有胸部X光图像的PNG格式文件
- **用途**: 作为模型的输入图像

**注意**: 
- 如果下载的是DICOM格式，需要先转换为PNG格式
- PNG格式更简单，推荐使用

### 2. 报告文件（必需）

- **下载位置**: 在FAQ页面的"Chest X-ray images in Open-i"部分，点击"Reports"链接
- **内容**: 与图像关联的文本报告（XML格式）
- **用途**: 作为模型的训练标签（ground truth文本）

### 3. 术语映射文件（可选）

- **文件**: `radiology_vocabulary_final.xlsx`
- **用途**: 帮助理解医学术语映射，对数据处理有帮助但不是必需的

## 下载后的文件结构

下载后，您可能会得到类似这样的文件结构：

```
下载文件夹/
├── images/              # PNG图像文件夹
│   ├── CXR1_IM-0001-1001.png
│   ├── CXR1_IM-0001-1002.png
│   └── ...
├── reports/             # 报告文件夹（XML格式）
│   ├── report1.xml
│   ├── report2.xml
│   └── ...
└── radiology_vocabulary_final.xlsx  # 术语映射（可选）
```

## 数据转换步骤

### 步骤1: 解析XML报告文件

报告文件通常是XML格式，需要提取文本内容。XML文件可能包含以下字段：
- `<AbstractText>` - 摘要文本
- `<MeSH>` - 医学主题词
- `<finding>` - 发现
- `<impression>` - 印象/诊断

### 步骤2: 匹配图像和报告

根据XML标签或文件名，将图像与对应的报告匹配。

**注意**: 多个图像可能对应一个报告，需要根据实际情况处理。

### 步骤3: 转换为JSON格式

将匹配后的数据转换为项目所需的JSON格式：

```json
[
  {
    "image_path": "images/CXR1_IM-0001-1001.png",
    "report": "Frontal chest X-ray showing cardiomegaly with pulmonary edema."
  },
  {
    "image_path": "images/CXR1_IM-0001-1002.png",
    "report": "Normal chest X-ray with no acute findings."
  }
]
```

### 步骤4: 数据集划分

将数据划分为训练集、验证集和测试集（建议比例：70% / 15% / 15%）

## 使用API获取数据（替代方法）

如果您熟悉API，也可以使用Open-i的API服务：

```
https://openi.nlm.nih.gov/services
```

使用过滤器：`"Indiana U. Chest X-rays (iu)"`

这样可以更灵活地获取和匹配图像-报告对。

## 数据准备脚本

项目中的 `prepare_data.py` 提供了数据转换的框架。您需要根据实际下载的数据格式进行修改：

1. 如果报告是XML格式，需要解析XML
2. 如果报告是其他格式（如CSV、TXT），相应调整解析逻辑
3. 确保图像路径正确匹配

### 示例：解析XML报告

```python
import xml.etree.ElementTree as ET

def parse_xml_report(xml_file):
    tree = ET.parse(xml_file)
    root = tree.getroot()
    
    # 提取文本内容（根据实际XML结构调整）
    report_text = ""
    for elem in root.iter():
        if elem.text and elem.tag in ['AbstractText', 'finding', 'impression']:
            report_text += elem.text + " "
    
    return report_text.strip()
```

## 常见问题

### Q: 如果下载的是DICOM格式怎么办？

A: 可以使用以下工具转换：
- Python: 使用`pydicom`和`PIL`库
- 在线工具: 各种DICOM到PNG转换器
- 医学图像软件: 如ImageJ

### Q: 如何知道哪个图像对应哪个报告？

A: 
- 检查XML文件中的图像ID或文件名
- 使用API获取匹配信息
- 根据文件名模式匹配

### Q: 报告文本在哪里？

A: 报告文本通常在XML文件的以下标签中：
- `<AbstractText>`
- `<finding>`
- `<impression>`
- 或其他描述性文本字段

### Q: 数据量有多大？

A: IU X-Ray数据集包含数千个图像-报告对，具体数量请查看下载页面。

## 数据使用注意事项

根据数据集使用指南：

1. **不要分享**: 不要将数据集分享到研究组/组织外部
2. **引用要求**: 在发表论文时必须引用：
   - 数据来源: National Library of Medicine, National Institutes of Health, Bethesda, MD, USA
   - 论文: https://pubmed.ncbi.nlm.nih.gov/26133894/
3. **报告错误**: 如果发现数据错误或不一致，请报告

## 快速检查清单

下载完成后，确认：

- [ ] PNG图像文件已下载
- [ ] 报告文件已下载
- [ ] 图像和报告可以匹配
- [ ] 数据已转换为JSON格式
- [ ] 数据集已划分为train/val/test
- [ ] JSON文件格式正确
- [ ] 图像路径在JSON中正确

完成以上步骤后，您就可以开始训练模型了！

