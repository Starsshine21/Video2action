#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent
from xml.sax.saxutils import escape

from PIL import Image


SLIDE_W = 12_192_000
SLIDE_H = 6_858_000
EMU_PER_INCH = 914_400

BG = "F6F8F3"
CARD = "FFFFFF"
BORDER = "D7E2D0"
TITLE = "1E3A2D"
TEXT = "2E3A41"
MUTED = "6B7A72"
ACCENT = "78B833"
ACCENT_DARK = "5D9122"
ACCENT_LIGHT = "EAF5DA"
WARM = "FFF5E8"
WARM_BORDER = "E6D2B0"


def emu(inches: float) -> int:
    return int(inches * EMU_PER_INCH)


def rgb_fill(color: str | None) -> str:
    if not color:
        return "<a:noFill/>"
    return f'<a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'


def line_xml(color: str | None, width: int = 12700) -> str:
    if not color:
        return "<a:ln><a:noFill/></a:ln>"
    return f'<a:ln w="{width}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill></a:ln>'


def text_paragraphs(
    text: str,
    size: int,
    color: str,
    bold: bool = False,
    italic: bool = False,
    align: str = "l",
) -> str:
    paras = []
    for line in text.split("\n"):
        safe = escape(line)
        paras.append(
            f"""
            <a:p>
              <a:pPr algn="{align}"/>
              <a:r>
                <a:rPr lang="zh-CN" sz="{size * 100}" b="{1 if bold else 0}" i="{1 if italic else 0}">
                  <a:solidFill><a:srgbClr val="{color}"/></a:solidFill>
                  <a:latin typeface="Aptos"/>
                  <a:ea typeface="Microsoft YaHei"/>
                  <a:cs typeface="Arial"/>
                </a:rPr>
                <a:t>{safe}</a:t>
              </a:r>
              <a:endParaRPr lang="zh-CN" sz="{size * 100}">
                <a:latin typeface="Aptos"/>
                <a:ea typeface="Microsoft YaHei"/>
                <a:cs typeface="Arial"/>
              </a:endParaRPr>
            </a:p>
            """
        )
    return "".join(paras)


def fit_inside(img_w: int, img_h: int, box_w: int, box_h: int) -> tuple[int, int, int, int]:
    scale = min(box_w / img_w, box_h / img_h)
    draw_w = int(img_w * scale)
    draw_h = int(img_h * scale)
    x = (box_w - draw_w) // 2
    y = (box_h - draw_h) // 2
    return x, y, draw_w, draw_h


@dataclass
class MediaPart:
    internal_name: str
    payload: bytes


class Deck:
    def __init__(self) -> None:
        self.slides: list[Slide] = []
        self.media_map: dict[Path, MediaPart] = {}

    def ensure_media(self, image_path: Path) -> str:
        image_path = image_path.resolve()
        if image_path not in self.media_map:
            ext = image_path.suffix.lower().lstrip(".")
            if ext == "jpeg":
                ext = "jpg"
            internal = f"ppt/media/image{len(self.media_map) + 1}.{ext}"
            self.media_map[image_path] = MediaPart(internal_name=internal, payload=image_path.read_bytes())
        return self.media_map[image_path].internal_name

    def add_slide(self) -> "Slide":
        slide = Slide(deck=self, index=len(self.slides) + 1)
        self.slides.append(slide)
        return slide

    def write(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", self._content_types())
            zf.writestr("_rels/.rels", self._root_rels())
            zf.writestr("docProps/core.xml", self._core_props())
            zf.writestr("docProps/app.xml", self._app_props())
            zf.writestr("ppt/presentation.xml", self._presentation_xml())
            zf.writestr("ppt/_rels/presentation.xml.rels", self._presentation_rels())
            zf.writestr("ppt/slideMasters/slideMaster1.xml", self._slide_master())
            zf.writestr(
                "ppt/slideMasters/_rels/slideMaster1.xml.rels",
                self._slide_master_rels(),
            )
            zf.writestr("ppt/slideLayouts/slideLayout1.xml", self._slide_layout())
            zf.writestr(
                "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
                self._slide_layout_rels(),
            )
            zf.writestr("ppt/theme/theme1.xml", self._theme_xml())
            for idx, slide in enumerate(self.slides, start=1):
                zf.writestr(f"ppt/slides/slide{idx}.xml", slide.slide_xml())
                zf.writestr(f"ppt/slides/_rels/slide{idx}.xml.rels", slide.rels_xml())
            for media in self.media_map.values():
                zf.writestr(media.internal_name, media.payload)

    def _content_types(self) -> str:
        slide_overrides = "\n".join(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            for i in range(1, len(self.slides) + 1)
        )
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
              <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
              <Default Extension="xml" ContentType="application/xml"/>
              <Default Extension="png" ContentType="image/png"/>
              <Default Extension="jpg" ContentType="image/jpeg"/>
              <Default Extension="jpeg" ContentType="image/jpeg"/>
              <Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
              <Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
              <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
              <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
              <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
              <Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
              {slide_overrides}
            </Types>
            """
        ).strip()

    def _root_rels(self) -> str:
        return dedent(
            """\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
              <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
              <Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
            </Relationships>
            """
        ).strip()

    def _core_props(self) -> str:
        now = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
              xmlns:dc="http://purl.org/dc/elements/1.1/"
              xmlns:dcterms="http://purl.org/dc/terms/"
              xmlns:dcmitype="http://purl.org/dc/dcmitype/"
              xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
              <dc:title>DreamZero 论文汇报</dc:title>
              <dc:creator>Codex</dc:creator>
              <cp:lastModifiedBy>Codex</cp:lastModifiedBy>
              <dcterms:created xsi:type="dcterms:W3CDTF">{now}</dcterms:created>
              <dcterms:modified xsi:type="dcterms:W3CDTF">{now}</dcterms:modified>
            </cp:coreProperties>
            """
        ).strip()

    def _app_props(self) -> str:
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"
              xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">
              <Application>Microsoft Office PowerPoint</Application>
              <Slides>{len(self.slides)}</Slides>
              <PresentationFormat>Widescreen</PresentationFormat>
            </Properties>
            """
        ).strip()

    def _presentation_xml(self) -> str:
        slide_refs = "\n".join(
            f'<p:sldId id="{255 + idx}" r:id="rId{idx + 1}"/>' for idx in range(1, len(self.slides) + 1)
        )
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
              xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
              xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
              saveSubsetFonts="1" autoCompressPictures="0">
              <p:sldMasterIdLst>
                <p:sldMasterId id="2147483648" r:id="rId1"/>
              </p:sldMasterIdLst>
              <p:sldIdLst>
                {slide_refs}
              </p:sldIdLst>
              <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>
              <p:notesSz cx="6858000" cy="9144000"/>
              <p:defaultTextStyle/>
            </p:presentation>
            """
        ).strip()

    def _presentation_rels(self) -> str:
        rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        ]
        rels.extend(
            f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            for i in range(1, len(self.slides) + 1)
        )
        body = "\n  ".join(rels)
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              {body}
            </Relationships>
            """
        ).strip()

    def _slide_master(self) -> str:
        return dedent(
            """\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
              xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
              xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
              <p:cSld name="Codex Master">
                <p:spTree>
                  <p:nvGrpSpPr>
                    <p:cNvPr id="1" name=""/>
                    <p:cNvGrpSpPr/>
                    <p:nvPr/>
                  </p:nvGrpSpPr>
                  <p:grpSpPr>
                    <a:xfrm>
                      <a:off x="0" y="0"/>
                      <a:ext cx="0" cy="0"/>
                      <a:chOff x="0" y="0"/>
                      <a:chExt cx="0" cy="0"/>
                    </a:xfrm>
                  </p:grpSpPr>
                </p:spTree>
              </p:cSld>
              <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
              <p:sldLayoutIdLst>
                <p:sldLayoutId id="1" r:id="rId1"/>
              </p:sldLayoutIdLst>
              <p:txStyles>
                <p:titleStyle/>
                <p:bodyStyle/>
                <p:otherStyle/>
              </p:txStyles>
            </p:sldMaster>
            """
        ).strip()

    def _slide_master_rels(self) -> str:
        return dedent(
            """\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
              <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="../theme/theme1.xml"/>
            </Relationships>
            """
        ).strip()

    def _slide_layout(self) -> str:
        return dedent(
            """\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
              xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
              xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"
              type="blank" preserve="1">
              <p:cSld name="Blank">
                <p:spTree>
                  <p:nvGrpSpPr>
                    <p:cNvPr id="1" name=""/>
                    <p:cNvGrpSpPr/>
                    <p:nvPr/>
                  </p:nvGrpSpPr>
                  <p:grpSpPr>
                    <a:xfrm>
                      <a:off x="0" y="0"/>
                      <a:ext cx="0" cy="0"/>
                      <a:chOff x="0" y="0"/>
                      <a:chExt cx="0" cy="0"/>
                    </a:xfrm>
                  </p:grpSpPr>
                </p:spTree>
              </p:cSld>
              <p:clrMapOvr>
                <a:masterClrMapping/>
              </p:clrMapOvr>
            </p:sldLayout>
            """
        ).strip()

    def _slide_layout_rels(self) -> str:
        return dedent(
            """\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
            </Relationships>
            """
        ).strip()

    def _theme_xml(self) -> str:
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="DreamZero Theme">
              <a:themeElements>
                <a:clrScheme name="DreamZero">
                  <a:dk1><a:srgbClr val="{TITLE}"/></a:dk1>
                  <a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
                  <a:dk2><a:srgbClr val="{TEXT}"/></a:dk2>
                  <a:lt2><a:srgbClr val="{BG}"/></a:lt2>
                  <a:accent1><a:srgbClr val="{ACCENT}"/></a:accent1>
                  <a:accent2><a:srgbClr val="E67E22"/></a:accent2>
                  <a:accent3><a:srgbClr val="4F8FBA"/></a:accent3>
                  <a:accent4><a:srgbClr val="C05B4D"/></a:accent4>
                  <a:accent5><a:srgbClr val="A483D8"/></a:accent5>
                  <a:accent6><a:srgbClr val="68777E"/></a:accent6>
                  <a:hlink><a:srgbClr val="0563C1"/></a:hlink>
                  <a:folHlink><a:srgbClr val="954F72"/></a:folHlink>
                </a:clrScheme>
                <a:fontScheme name="DreamZero Fonts">
                  <a:majorFont>
                    <a:latin typeface="Aptos Display"/>
                    <a:ea typeface="Microsoft YaHei"/>
                    <a:cs typeface="Arial"/>
                  </a:majorFont>
                  <a:minorFont>
                    <a:latin typeface="Aptos"/>
                    <a:ea typeface="Microsoft YaHei"/>
                    <a:cs typeface="Arial"/>
                  </a:minorFont>
                </a:fontScheme>
                <a:fmtScheme name="DreamZero Format">
                  <a:fillStyleLst>
                    <a:solidFill><a:schemeClr val="lt1"/></a:solidFill>
                    <a:solidFill><a:schemeClr val="accent1"/></a:solidFill>
                    <a:gradFill rotWithShape="1">
                      <a:gsLst>
                        <a:gs pos="0"><a:schemeClr val="lt1"/></a:gs>
                        <a:gs pos="100000"><a:schemeClr val="lt2"/></a:gs>
                      </a:gsLst>
                      <a:lin ang="5400000" scaled="0"/>
                    </a:gradFill>
                  </a:fillStyleLst>
                  <a:lnStyleLst>
                    <a:ln w="9525"><a:solidFill><a:schemeClr val="accent1"/></a:solidFill></a:ln>
                    <a:ln w="25400"><a:solidFill><a:schemeClr val="accent1"/></a:solidFill></a:ln>
                    <a:ln w="38100"><a:solidFill><a:schemeClr val="accent1"/></a:solidFill></a:ln>
                  </a:lnStyleLst>
                  <a:effectStyleLst>
                    <a:effectStyle><a:effectLst/></a:effectStyle>
                    <a:effectStyle><a:effectLst/></a:effectStyle>
                    <a:effectStyle><a:effectLst/></a:effectStyle>
                  </a:effectStyleLst>
                  <a:bgFillStyleLst>
                    <a:solidFill><a:schemeClr val="lt2"/></a:solidFill>
                    <a:solidFill><a:schemeClr val="lt1"/></a:solidFill>
                    <a:gradFill rotWithShape="1">
                      <a:gsLst>
                        <a:gs pos="0"><a:schemeClr val="lt2"/></a:gs>
                        <a:gs pos="100000"><a:schemeClr val="lt1"/></a:gs>
                      </a:gsLst>
                      <a:lin ang="5400000" scaled="0"/>
                    </a:gradFill>
                  </a:bgFillStyleLst>
                </a:fmtScheme>
              </a:themeElements>
              <a:objectDefaults/>
              <a:extraClrSchemeLst/>
            </a:theme>
            """
        ).strip()


class Slide:
    def __init__(self, deck: Deck, index: int) -> None:
        self.deck = deck
        self.index = index
        self.shapes: list[str] = []
        self.relationships: list[str] = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        ]
        self.next_shape_id = 2

    def _new_shape_id(self) -> int:
        sid = self.next_shape_id
        self.next_shape_id += 1
        return sid

    def add_frame(self, section: str, title: str, source: str) -> None:
        self.add_rect(0.78, 0.34, 11.8, 0.06, fill=ACCENT)
        self.add_textbox(
            0.82,
            0.12,
            2.2,
            0.34,
            section,
            size=10,
            color=TITLE,
            fill=ACCENT_LIGHT,
            line=ACCENT,
            round_rect=True,
            anchor="ctr",
        )
        self.add_textbox(0.82, 0.58, 11.4, 0.55, title, size=28, color=TITLE, bold=True)
        self.add_textbox(0.82, 7.08, 10.5, 0.2, source, size=9, color=MUTED)
        self.add_textbox(12.1, 7.04, 0.45, 0.25, str(self.index), size=10, color=MUTED, align="r")

    def add_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill: str,
        line: str | None = None,
        round_rect: bool = False,
    ) -> None:
        sid = self._new_shape_id()
        geom = "roundRect" if round_rect else "rect"
        self.shapes.append(
            dedent(
                f"""\
                <p:sp>
                  <p:nvSpPr>
                    <p:cNvPr id="{sid}" name="Shape {sid}"/>
                    <p:cNvSpPr/>
                    <p:nvPr/>
                  </p:nvSpPr>
                  <p:spPr>
                    <a:xfrm>
                      <a:off x="{emu(x)}" y="{emu(y)}"/>
                      <a:ext cx="{emu(w)}" cy="{emu(h)}"/>
                    </a:xfrm>
                    <a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>
                    {rgb_fill(fill)}
                    {line_xml(line)}
                  </p:spPr>
                  <p:txBody><a:bodyPr/><a:lstStyle/><a:p/></p:txBody>
                </p:sp>
                """
            )
        )

    def add_textbox(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        text: str,
        *,
        size: int = 18,
        color: str = TEXT,
        bold: bool = False,
        italic: bool = False,
        align: str = "l",
        fill: str | None = None,
        line: str | None = None,
        round_rect: bool = False,
        anchor: str = "t",
        margin: float = 0.12,
    ) -> None:
        sid = self._new_shape_id()
        geom = "roundRect" if round_rect else "rect"
        self.shapes.append(
            dedent(
                f"""\
                <p:sp>
                  <p:nvSpPr>
                    <p:cNvPr id="{sid}" name="TextBox {sid}"/>
                    <p:cNvSpPr txBox="1"/>
                    <p:nvPr/>
                  </p:nvSpPr>
                  <p:spPr>
                    <a:xfrm>
                      <a:off x="{emu(x)}" y="{emu(y)}"/>
                      <a:ext cx="{emu(w)}" cy="{emu(h)}"/>
                    </a:xfrm>
                    <a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>
                    {rgb_fill(fill)}
                    {line_xml(line)}
                  </p:spPr>
                  <p:txBody>
                    <a:bodyPr wrap="square" anchor="{anchor}" lIns="{emu(margin)}" rIns="{emu(margin)}" tIns="{emu(margin / 2)}" bIns="{emu(margin / 2)}"/>
                    <a:lstStyle/>
                    {text_paragraphs(text, size=size, color=color, bold=bold, italic=italic, align=align)}
                  </p:txBody>
                </p:sp>
                """
            )
        )

    def add_image(self, image_path: Path, x: float, y: float, w: float, h: float, line: str | None = BORDER) -> None:
        image_path = image_path.resolve()
        media_name = self.deck.ensure_media(image_path)
        rid = f"rId{len(self.relationships) + 1}"
        self.relationships.append(
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/{Path(media_name).name}"/>'
        )
        sid = self._new_shape_id()
        with Image.open(image_path) as img:
            inner_x, inner_y, draw_w, draw_h = fit_inside(img.width, img.height, emu(w), emu(h))
        x_emu = emu(x) + inner_x
        y_emu = emu(y) + inner_y
        w_emu = draw_w
        h_emu = draw_h
        stroke = line_xml(line) if line else "<a:ln><a:noFill/></a:ln>"
        self.shapes.append(
            dedent(
                f"""\
                <p:pic>
                  <p:nvPicPr>
                    <p:cNvPr id="{sid}" name="Picture {sid}"/>
                    <p:cNvPicPr>
                      <a:picLocks noChangeAspect="1"/>
                    </p:cNvPicPr>
                    <p:nvPr/>
                  </p:nvPicPr>
                  <p:blipFill>
                    <a:blip r:embed="{rid}"/>
                    <a:stretch><a:fillRect/></a:stretch>
                  </p:blipFill>
                  <p:spPr>
                    <a:xfrm>
                      <a:off x="{x_emu}" y="{y_emu}"/>
                      <a:ext cx="{w_emu}" cy="{h_emu}"/>
                    </a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                    {stroke}
                  </p:spPr>
                </p:pic>
                """
            )
        )

    def slide_xml(self) -> str:
        body = "\n".join(self.shapes)
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
              xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
              xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
              <p:cSld>
                <p:bg>
                  <p:bgPr>
                    <a:solidFill><a:srgbClr val="{BG}"/></a:solidFill>
                    <a:effectLst/>
                  </p:bgPr>
                </p:bg>
                <p:spTree>
                  <p:nvGrpSpPr>
                    <p:cNvPr id="1" name=""/>
                    <p:cNvGrpSpPr/>
                    <p:nvPr/>
                  </p:nvGrpSpPr>
                  <p:grpSpPr>
                    <a:xfrm>
                      <a:off x="0" y="0"/>
                      <a:ext cx="0" cy="0"/>
                      <a:chOff x="0" y="0"/>
                      <a:chExt cx="0" cy="0"/>
                    </a:xfrm>
                  </p:grpSpPr>
                  {body}
                </p:spTree>
              </p:cSld>
              <p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr>
            </p:sld>
            """
        ).strip()

    def rels_xml(self) -> str:
        body = "\n  ".join(self.relationships)
        return dedent(
            f"""\
            <?xml version="1.0" encoding="UTF-8" standalone="yes"?>
            <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
              {body}
            </Relationships>
            """
        ).strip()


def ensure_highres_pages(pdf_path: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    sentinel = out_dir / "page-16.png"
    if sentinel.exists():
        return out_dir
    subprocess.run(
        [
            "pdftoppm",
            "-png",
            "-r",
            "180",
            "-f",
            "6",
            "-l",
            "16",
            str(pdf_path),
            str(out_dir / "page"),
        ],
        check=True,
    )
    return out_dir


def scale_box(box: tuple[int, int, int, int], size: tuple[int, int], base: tuple[int, int] = (596, 842)) -> tuple[int, int, int, int]:
    sx = size[0] / base[0]
    sy = size[1] / base[1]
    x1, y1, x2, y2 = box
    return int(x1 * sx), int(y1 * sy), int(x2 * sx), int(y2 * sy)


def crop_assets(asset_root: Path) -> dict[str, Path]:
    pdf_path = asset_root / "2602.15922.pdf"
    hi_pages = ensure_highres_pages(pdf_path, asset_root / "pages_180")
    derived = asset_root / "derived"
    derived.mkdir(parents=True, exist_ok=True)

    boxes = {
        "fig4_arch": ("page-06.png", (45, 70, 555, 330)),
        "fig5_flash": ("page-09.png", (70, 220, 540, 570)),
        "fig6_data": ("page-11.png", (40, 70, 560, 430)),
        "fig8_seen": ("page-13.png", (70, 200, 560, 480)),
        "fig9_unseen": ("page-14.png", (50, 110, 560, 470)),
        "fig10_post": ("page-15.png", (50, 80, 560, 330)),
        "fig11_transfer": ("page-15.png", (65, 560, 545, 760)),
        "fig12_adapt": ("page-16.png", (55, 450, 550, 720)),
    }

    result = {"overview": asset_root / "project_overview.png"}
    for name, (page_file, box) in boxes.items():
        target = derived / f"{name}.png"
        if not target.exists():
            source = hi_pages / page_file
            with Image.open(source) as img:
                crop = img.crop(scale_box(box, img.size))
                crop.save(target)
        result[name] = target
    return result


def add_stat_card(slide: Slide, x: float, y: float, w: float, h: float, number: str, label: str) -> None:
    slide.add_textbox(x, y, w, h, f"{number}\n{label}", size=20, color=TITLE, bold=True, fill=CARD, line=BORDER, round_rect=True, anchor="ctr")


def build_deck(images: dict[str, Path]) -> tuple[Deck, list[tuple[str, list[str]]]]:
    deck = Deck()
    notes: list[tuple[str, list[str]]] = []

    slide = deck.add_slide()
    slide.add_rect(0.78, 0.34, 11.8, 0.06, fill=ACCENT)
    slide.add_textbox(0.82, 0.12, 2.4, 0.34, "组会汇报 / DreamZero", size=10, color=TITLE, fill=ACCENT_LIGHT, line=ACCENT, round_rect=True, anchor="ctr")
    slide.add_textbox(0.84, 0.9, 4.9, 1.15, "World Action Models\nare Zero-shot Policies", size=24, color=TITLE, bold=True)
    slide.add_textbox(0.84, 2.0, 4.8, 0.6, "DreamZero 论文汇报\narXiv: 2602.15922", size=16, color=ACCENT_DARK, bold=True)
    slide.add_textbox(
        0.84,
        2.8,
        4.85,
        2.55,
        "一句话结论\n"
        "• 作者把 policy 改成了 world action model：同时预测未来视频和连续动作。\n"
        "• 这样可以更好地利用 heterogeneous、non-repetitive 数据，zero-shot 做新动作。\n"
        "• 最大亮点是 unseen task 泛化、cross-embodiment transfer，以及把 14B 视频扩散模型压到实时控制。",
        size=15,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_image(images["overview"], 6.0, 0.95, 6.0, 5.8, line=None)
    slide.add_textbox(0.82, 7.08, 10.8, 0.2, "Source: Figure 1 and project page, Ye et al. (2026).", size=9, color=MUTED)
    slide.add_textbox(12.1, 7.04, 0.45, 0.25, "1", size=10, color=MUTED, align="r")
    notes.append(
        (
            "封面与总览",
            [
                "开场先讲一句话版本：DreamZero 不是在 VLA 上再加一个世界模型，而是直接把联合视频-动作生成当作 policy。",
                "这页只要把 Figure 1 讲顺：多样数据预训练，得到 zero-shot 任务泛化、跨 embodiment transfer、以及少量数据适配新机器人。",
                "给听众一个预期：后面重点看三件事，方法为什么成立、实验到底强在哪里、代价是什么。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("1. 动机", "为什么作者要从 VLA 转向 WAM", "Source: Introduction, Ye et al. (2026).")
    slide.add_textbox(
        0.84,
        1.45,
        5.7,
        2.55,
        "VLA 的问题\n"
        "• 语义泛化可以，但 new motion / new skill 很弱。\n"
        "• 直接学 observation → action，很难吃下 non-repetitive、长轨迹、异质数据。\n"
        "• 在 unseen environment 里经常只会“靠近目标、尝试抓取”，动作语义并不对。",
        size=17,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_textbox(
        6.7,
        1.45,
        5.1,
        2.55,
        "DreamZero 的假设\n"
        "• 先用视频扩散模型继承时空先验，再 jointly predict future video + action。\n"
        "• 动作学习更像从“预测出的视觉未来”里解出 motor command。\n"
        "• 因而更适合从有用但不规整的真实世界数据中学策略。",
        size=17,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    add_stat_card(slide, 0.96, 4.4, 2.5, 1.1, "2×+", "unseen task / env\n优于最强 VLA")
    add_stat_card(slide, 3.75, 4.4, 2.5, 1.1, "10–20 min", "video-only transfer\n即可提升表现")
    add_stat_card(slide, 6.54, 4.4, 2.5, 1.1, "30 min", "适配新 robot\n仍保留语言跟随")
    add_stat_card(slide, 9.33, 4.4, 2.5, 1.1, "38×", "推理加速\n做到 7Hz")
    slide.add_textbox(
        0.96,
        5.9,
        10.9,
        0.72,
        "最核心的叙事线：作者认为“能不能想象未来会发生什么”比“能不能直接回归动作”更关键。",
        size=17,
        color=ACCENT_DARK,
        bold=True,
        fill=ACCENT_LIGHT,
        line=ACCENT,
        round_rect=True,
        anchor="ctr",
    )
    notes.append(
        (
            "动机",
            [
                "这一页建议先把 VLA 的失败模式说清楚：它懂词义，不代表它会新的动作模式。",
                "再强调 DreamZero 的核心假设：视频模型已经学了大量物理和时空先验，机器人策略应该借这个先验，而不是只做动作模仿。",
                "过渡句可以是：所以问题变成，怎样把视频扩散模型真正改造成一个可闭环执行的 policy。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("2. 方法", "DreamZero：联合预测未来视频和动作", "Source: Figure 4 and Section 3.1, Ye et al. (2026).")
    slide.add_textbox(
        0.82,
        1.42,
        4.15,
        4.65,
        "关键设计\n"
        "• Backbone: Wan2.1-I2V-14B 视频扩散模型。\n"
        "• 一个 end-to-end 模型同时 denoise video latent 和 action chunk，不拆成 video model + IDM 两个模块。\n"
        "• 视频采用 autoregressive chunk generation，训练时做 teacher forcing。\n"
        "• 闭环推理时，每执行完一个 action chunk，就把真实观察回填到 KV cache，避免误差滚雪球。",
        size=16,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_textbox(
        0.95,
        5.95,
        3.9,
        0.75,
        "作者为什么坚持 AR？\n保 native FPS 对齐、能用 KV cache、动作更平滑。",
        size=15,
        color=ACCENT_DARK,
        bold=True,
        fill=ACCENT_LIGHT,
        line=ACCENT,
        round_rect=True,
        anchor="ctr",
    )
    slide.add_image(images["fig4_arch"], 5.2, 1.45, 6.7, 4.8)
    notes.append(
        (
            "方法",
            [
                "讲图时重点说左边训练、右边推理。训练端是 joint video-action denoising，推理端是 closed-loop execution。",
                "这里不要陷到公式里，抓住三点就够：联合目标、autoregressive video、真实观察回填 KV cache。",
                "可以顺手指出：作者把 bidirectional WAM 当成对照，最后认为 AR 更适合真实闭环控制。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("3. 实时控制", "把 14B 视频扩散模型压到可实时执行", "Source: Section 3.2, Figure 5, Table 1, Table 3, Ye et al. (2026).")
    slide.add_textbox(
        0.82,
        1.4,
        5.15,
        4.6,
        "问题\n"
        "• 朴素 DreamZero 单个 action chunk 要 5.7s，根本没法闭环。\n\n"
        "怎么做快\n"
        "• Async closed-loop：机器人先执行上一段动作，模型并行预测下一段。\n"
        "• CFG parallelism + DiT caching。\n"
        "• torch.compile / CUDA Graphs / GPU scheduler / NVFP4。\n"
        "• DreamZero-Flash：训练时解耦 video 与 action 的噪声日程，让 1-step action denoising 也能工作。",
        size=16,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    add_stat_card(slide, 6.35, 1.5, 2.35, 1.05, "5.7s", "naive latency\nper chunk")
    add_stat_card(slide, 9.1, 1.5, 2.35, 1.05, "150ms", "DreamZero-Flash\n1-step latency")
    add_stat_card(slide, 6.35, 2.9, 2.35, 1.05, "38×", "GB200\ncumulative speedup")
    add_stat_card(slide, 9.1, 2.9, 2.35, 1.05, "~7Hz", "2× GB200\nclosed-loop control")
    slide.add_image(images["fig5_flash"], 6.2, 4.25, 5.55, 1.85)
    notes.append(
        (
            "实时控制",
            [
                "这页是工程亮点。先讲瓶颈：视频扩散模型天然慢，原版要 5.7 秒一个 chunk。",
                "然后讲他们不是只靠量化，而是同时改系统、实现和训练目标，其中最关键的是 DreamZero-Flash。",
                "你可以直接给结论：4-step DreamZero 在表 bussing 上 83%，硬砍成 1-step 会掉到 52%，但 Flash 1-step 能回到 74%，速度同时变成 150ms。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("4. 数据与评测", "作者故意用“多样而不重复”的真实世界数据", "Source: Figure 6 and Section 4, Ye et al. (2026).")
    slide.add_textbox(
        0.82,
        1.42,
        4.55,
        3.75,
        "预训练数据\n"
        "• AgiBot G1: 约 500 小时 teleoperation。\n"
        "• 22 个真实环境，7.2K episodes。\n"
        "• 每个 episode 平均 4.4 分钟、42.4 个 subtasks。\n"
        "• 作者要证明：WAM 可以从“有用但不整齐”的长轨迹里学，而不是依赖大量重复 demo。\n\n"
        "评测\n"
        "• Seen tasks：训练任务，但环境/物体都未见过。\n"
        "• Unseen tasks：动作模式本身未在训练里出现。",
        size=16,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_image(images["fig6_data"], 5.7, 1.45, 6.0, 4.25)
    add_stat_card(slide, 0.95, 5.75, 2.2, 0.95, "500h", "AgiBot G1\ndiverse teleop")
    add_stat_card(slide, 3.35, 5.75, 2.2, 0.95, "22", "real-world\nenvironments")
    add_stat_card(slide, 5.75, 5.75, 2.2, 0.95, "42.4", "subtasks\nper episode")
    slide.add_textbox(
        8.3,
        5.7,
        3.45,
        1.0,
        "对比基线\nGR00T N1.6 和 π0.5\n同时给 scratch / pretrained 两种初始化。",
        size=15,
        color=TITLE,
        bold=True,
        fill=WARM,
        line=WARM_BORDER,
        round_rect=True,
        anchor="ctr",
    )
    notes.append(
        (
            "数据与评测",
            [
                "这页要强调数据哲学差异：作者不是追求每个任务重复很多次，而是追求环境广度和真实世界 utility。",
                "Figure 6 很适合说明 episode 很长、subtask 很密，这和常见机器人数据集很不一样。",
                "记得补一句：默认评测就是 unseen environment + unseen objects，所以不是插值测试。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("5. 结果一", "Seen tasks：DreamZero 明显更能吃 diverse data", "Source: Figure 8, Ye et al. (2026).")
    slide.add_textbox(
        0.82,
        1.42,
        4.05,
        3.45,
        "AgiBot G1\n"
        "• DreamZero 平均 task progress = 62.2%。\n"
        "• 最强 pretrained VLA = 27.4%。\n"
        "• scratch VLA 几乎为 0。\n\n"
        "解读\n"
        "• 说明 WAM 不只是“学会某些 object semantics”，而是真的能从多样轨迹里学到可泛化的 interaction dynamics。",
        size=16,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_textbox(
        0.95,
        5.1,
        3.8,
        0.9,
        "最值得记住的数字\n62.2% vs 27.4%\n约 2.3× 提升。",
        size=18,
        color=ACCENT_DARK,
        bold=True,
        fill=ACCENT_LIGHT,
        line=ACCENT,
        round_rect=True,
        anchor="ctr",
    )
    slide.add_image(images["fig8_seen"], 5.1, 1.45, 6.8, 4.95)
    notes.append(
        (
            "Seen tasks 结果",
            [
                "这页不要只报一个均值，先告诉听众这里其实已经是 OOD：任务见过，但环境和物体没见过。",
                "然后给主数字 62.2% vs 27.4%，点出最强基线已经做过大规模 cross-embodiment 预训练。",
                "这支撑论文第一个 claim：WAM 比 VLA 更适合从 diverse data 里学策略。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("6. 结果二", "Unseen tasks：最核心的 zero-shot 泛化证据", "Source: Figure 9, Ye et al. (2026).")
    slide.add_textbox(
        0.82,
        1.42,
        4.05,
        3.95,
        "10 个训练集中完全没有的任务\n"
        "• 例子：untie shoelaces、ironing、painting、shake hands。\n\n"
        "AgiBot G1\n"
        "• DreamZero: 39.5% 平均 task progress。\n"
        "• pretrained VLA: 16.3%。\n"
        "• scratch VLA: <1%。\n\n"
        "DROID-Franka\n"
        "• DreamZero: 49% progress / 22.5% success。",
        size=16,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_image(images["fig9_unseen"], 5.1, 1.45, 6.85, 5.0)
    slide.add_textbox(
        0.95,
        5.65,
        3.8,
        0.82,
        "作者的解释：失败多数来自视频预测错了，动作提取本身反而跟得很忠实。",
        size=14,
        color=TITLE,
        bold=True,
        fill=WARM,
        line=WARM_BORDER,
        round_rect=True,
        anchor="ctr",
    )
    notes.append(
        (
            "Unseen tasks 结果",
            [
                "这是整篇论文最强的一页，重点是任务本身没见过，不是只换环境。",
                "建议直接举 1 到 2 个具体任务名称，听众会更直观地感受到作者不是在做轻微分布偏移。",
                "最后补一句作者的观察：如果视频 backbone 更强，WAM 性能应该还能继续涨，因为 action head 往往在忠实执行生成出来的未来。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("7. 结果三", "Post-training 后，环境泛化能力没有被磨掉", "Source: Figure 10, Ye et al. (2026).")
    slide.add_textbox(
        0.82,
        1.46,
        4.55,
        4.3,
        "作者在 3 个下游任务上继续 finetune\n"
        "• shirt folding\n"
        "• fruit packing\n"
        "• table bussing\n\n"
        "结果\n"
        "• DreamZero 在三个任务上都不输 VLA。\n"
        "• fruit packing 上优势最明显。\n"
        "• 更重要的是：post-training 之后仍在 unseen environment 里评测，说明它保住了环境泛化能力。",
        size=16,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_image(images["fig10_post"], 5.75, 1.6, 6.0, 2.7)
    slide.add_textbox(
        5.85,
        4.7,
        5.8,
        1.05,
        "我会这样解读这页：WAM 不是只会“零样本炫技”，它也能作为 post-training 的更强起点。",
        size=17,
        color=ACCENT_DARK,
        bold=True,
        fill=ACCENT_LIGHT,
        line=ACCENT,
        round_rect=True,
        anchor="ctr",
    )
    notes.append(
        (
            "Post-training",
            [
                "这页很适合反驳一个常见质疑：是不是 zero-shot 强，但一 finetune 就过拟合了。",
                "作者的答案是否定的。即使继续做 task-specific post-training，DreamZero 还是能保留 environment generalization。",
                "你可以把它总结成：WAM 既是更强的 zero-shot policy，也是更强的 finetuning 初始化。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("8. Transfer", "Cross-embodiment transfer 和 few-shot 适配都很亮眼", "Source: Figure 11, Figure 12, Table 2, Ye et al. (2026).")
    add_stat_card(slide, 0.88, 1.36, 2.45, 0.95, "38.3 → 55.4", "robot→robot\n仅 20 分钟视频")
    add_stat_card(slide, 3.58, 1.36, 2.45, 0.95, "38.3 → 54.3", "human→robot\n仅 12 分钟视频")
    add_stat_card(slide, 6.28, 1.36, 2.45, 0.95, "~30 min", "新 embodiment\nplay data")
    add_stat_card(slide, 8.98, 1.36, 2.45, 0.95, "0 action labels", "transfer 阶段\n只用视频监督")
    slide.add_textbox(
        0.85,
        2.6,
        11.0,
        0.7,
        "这部分是论文最有野心的 claim：只要补视觉经验，不给动作标签，也能把 unseen task 表现往上推。",
        size=17,
        color=TITLE,
        bold=True,
        fill=WARM,
        line=WARM_BORDER,
        round_rect=True,
        anchor="ctr",
    )
    slide.add_image(images["fig11_transfer"], 0.9, 3.55, 5.4, 2.1)
    slide.add_image(images["fig12_adapt"], 6.65, 3.55, 5.2, 2.1)
    notes.append(
        (
            "跨 embodiment transfer",
            [
                "这里一定要讲清楚两件事：一是 transfer 阶段只用视频，不用 action label；二是人类视频也能带来提升。",
                "Table 2 的数字很好记：38.3 提到 55.4 或 54.3。",
                "few-shot adaptation 更像 bonus：作者把 AgiBot checkpoint 迁到 YAM，只给 30 分钟 play data，还能保持不错的语言跟随能力。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("9. Ablation", "作者证明：提升不是单靠“大模型”", "Source: Table 3 and Table 4, Ye et al. (2026).")
    add_stat_card(slide, 0.95, 1.55, 2.35, 1.05, "50% vs 33%", "diverse data\n> repetitive data")
    add_stat_card(slide, 3.55, 1.55, 2.35, 1.05, "50% vs 21%", "14B WAM\n> 5B WAM")
    add_stat_card(slide, 6.15, 1.55, 2.35, 1.05, "0%", "14B VLA 仍学不会\nPnP Easy")
    add_stat_card(slide, 8.75, 1.55, 2.35, 1.05, "3–4×", "AR inference\n快于 bidirectional")
    slide.add_textbox(
        0.88,
        3.1,
        10.9,
        2.7,
        "我认为这组 ablation 很关键\n"
        "• Data diversity 真有用：WAM 能从长轨迹和异质场景里提取 inverse dynamics 对应关系。\n"
        "• 扩大视频 backbone 也确实有收益，14B 明显强于 5B。\n"
        "• 但“只变大”不够：同样 14B 的 VLA 还是学不动 diverse data。\n"
        "• AR 与 BD 的平均分差不大，但 AR 动作更平滑、推理更快，所以更适合真实机器人。",
        size=17,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_textbox(
        1.05,
        6.0,
        10.55,
        0.65,
        "所以这篇论文真正的变量是“视频先验 + 联合目标 + diverse data + AR 设计”的组合，而不是单一大模型效应。",
        size=17,
        color=ACCENT_DARK,
        bold=True,
        fill=ACCENT_LIGHT,
        line=ACCENT,
        round_rect=True,
        anchor="ctr",
    )
    notes.append(
        (
            "消融",
            [
                "这页负责把因果关系讲干净，避免听众觉得提升只是因为作者用了更大的 backbone。",
                "最值得强调的是 14B VLA 仍然是 0%，说明问题不只是容量，而是建模方式。",
                "最后用一句话收束：DreamZero 的收益来自方法路线，而不是单点 trick。",
            ],
        )
    )

    slide = deck.add_slide()
    slide.add_frame("10. 讨论", "我会这样评价这篇论文", "Source: Discussion and my reading of the paper.")
    slide.add_textbox(
        0.84,
        1.45,
        3.55,
        3.6,
        "优点\n"
        "• 叙事完整：从世界模型假设，到系统实现，到实机结果都打通了。\n"
        "• unseen task 与 cross-embodiment 证据都很强。\n"
        "• 把“视频生成质量决定 policy 上限”说得很清楚。",
        size=17,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_textbox(
        4.62,
        1.45,
        3.55,
        3.6,
        "局限\n"
        "• 计算代价很高：2× GB200 才到约 7Hz。\n"
        "• 只在少数 embodiments 上验证，human-video scaling 仍很初步。\n"
        "• 许多结果报告 task progress，不是严格成功率。",
        size=17,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_textbox(
        8.4,
        1.45,
        3.45,
        3.6,
        "可追问的问题\n"
        "• 是否必须在推理时真的生成视频？\n"
        "• 更小的视频 backbone 能不能保住泛化？\n"
        "• 如果用大规模 egocentric human video，会不会把 transfer 再拉高？",
        size=17,
        color=TEXT,
        fill=CARD,
        line=BORDER,
        round_rect=True,
    )
    slide.add_textbox(
        0.95,
        5.55,
        10.9,
        0.85,
        "Take-home message\n如果目标是新动作、异质数据和跨 embodiment 泛化，WAM 可能比传统 VLA 更像下一条正路。",
        size=20,
        color=TITLE,
        bold=True,
        fill=ACCENT_LIGHT,
        line=ACCENT,
        round_rect=True,
        anchor="ctr",
    )
    notes.append(
        (
            "评价与结论",
            [
                "最后一页不要只夸，最好把优点、局限和可追问问题一起给出来，这样更像真正做过 paper reading。",
                "如果时间不够，就至少把计算代价和验证范围这两个限制说出来。",
                "结尾一句推荐用 take-home：当任务重点从 object semantics 转向新动作和世界动态时，WAM 路线很值得认真看。",
            ],
        )
    )

    return deck, notes


def write_notes(notes_path: Path, notes: list[tuple[str, list[str]]]) -> None:
    lines = [
        "# DreamZero 组会讲稿提纲",
        "",
        "论文：*World Action Models are Zero-shot Policies*",
        "arXiv: 2602.15922",
        "",
    ]
    for idx, (title, bullets) in enumerate(notes, start=1):
        lines.append(f"## Slide {idx} - {title}")
        lines.append("")
        for bullet in bullets:
            lines.append(f"- {bullet}")
        lines.append("")
    lines.extend(
        [
            "## 可能会被问到的问题",
            "",
            "- DreamZero 的优势，到底来自 joint video-action objective，还是更大的视频 backbone？",
            "- 为什么作者认为视频预测错误比动作提取错误更常见？这会不会暴露出评测偏差？",
            "- 2× GB200 才到 7Hz，工程上离真正可部署还差多远？",
            "",
        ]
    )
    notes_path.parent.mkdir(parents=True, exist_ok=True)
    notes_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    asset_root = repo_root / "paper_ppt_assets"
    images = crop_assets(asset_root)
    deck, notes = build_deck(images)

    out_dir = repo_root / "deliverables"
    pptx_path = out_dir / "dreamzero_2602_15922_talk_zh.pptx"
    notes_path = out_dir / "dreamzero_2602_15922_talk_notes.md"

    deck.write(pptx_path)
    write_notes(notes_path, notes)

    print(pptx_path)
    print(notes_path)


if __name__ == "__main__":
    main()
