"""Identify XML record sequences without discarding mixed or hierarchical content."""
import codecs

from lxml import etree


def is_xml_header(path):
    if path.suffix.lower() != ".hdr":
        return False
    with path.open("rb") as handle:
        prefix = handle.read(256)
    for marker, encoding in ((codecs.BOM_UTF32_LE, "utf-32"), (codecs.BOM_UTF32_BE, "utf-32"),
                             (codecs.BOM_UTF16_LE, "utf-16"), (codecs.BOM_UTF16_BE, "utf-16")):
        if prefix.startswith(marker):
            return prefix.decode(encoding, errors="ignore").lstrip().startswith("<")
    return prefix.removeprefix(codecs.BOM_UTF8).lstrip().startswith(b"<")


def xml_root(path):
    parser = etree.XMLParser(resolve_entities=False, no_network=True, remove_comments=True, remove_pis=True)
    tree = etree.parse(str(path), parser)
    if tree.docinfo.doctype:
        raise ValueError("XML with a DTD is not supported")
    return tree.getroot()


def xml_records(root):
    """A flat repeated child of the root is a table. Preserve identifiers as text."""
    if len(root) < 2 or root.attrib or (root.text or "").strip():
        return None
    rows = []
    for node in root:
        if node.tag != root[0].tag or (node.tail or "").strip() or (node.text or "").strip():
            return None
        row = {"@" + key: value for key, value in node.attrib.items()}
        for child in node:
            if len(child) or child.attrib or child.tag in row or (child.tail or "").strip():
                return None
            row[child.tag] = child.text
        if not row:
            return None
        rows.append(row)
    return rows
