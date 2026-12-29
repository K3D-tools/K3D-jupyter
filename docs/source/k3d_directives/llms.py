"""The documentation as plain text for language models: a Markdown twin of every page,
llms.txt (an index) and llms-full.txt (everything in one file), written after the HTML build."""
import os
import re
import sys
from html.parser import HTMLParser
from urllib.parse import urljoin

VOID = {'br', 'img', 'hr', 'input', 'meta', 'link', 'col', 'wbr', 'source'}
# never text for a reader: code of the embeds, their placeholders, the anchors of headings
DROPPED_TAGS = {'script', 'style', 'button', 'svg', 'colgroup', 'noscript'}
DROPPED_CLASSES = {'headerlink', 'k3d_plot', 'k3d_deferred', 'viewcode-link', 'viewcode-back'}
LANGUAGES = {'python3': 'python', 'ipython3': 'python', 'default': 'python', 'pycon': 'python',
             'ipython': 'python', 'console': 'bash', 'shell': 'bash', 'none': '', 'text': ''}
# the first page of the index and of the full text: what a model has to know before it writes
FIRST = 'user/agents'
SECTIONS = (
    ('Start here', lambda d: d in (FIRST, 'user/index', 'user/install', 'user/basics')),
    ('User guide', lambda d: d.startswith('user/')),
    ('Objects', lambda d: d.startswith('reference/factory.')),
    ('Gallery', lambda d: d.startswith('gallery/')),
    ('Optional', lambda d: True),
)


class Node:
    def __init__(self, tag, attrs=None):
        self.tag = tag
        self.attrs = dict(attrs or {})
        self.children = []

    @property
    def classes(self):
        return (self.attrs.get('class') or '').split()

    def text(self):
        return ''.join(c if isinstance(c, str) else c.text() for c in self.children
                       if isinstance(c, str) or not dropped(c))

    def find(self, test):
        for child in self.children:
            if isinstance(child, str):
                continue

            if test(child):
                return child

            found = child.find(test)

            if found is not None:
                return found

        return None


def dropped(node):
    return node.tag in DROPPED_TAGS or bool(DROPPED_CLASSES.intersection(node.classes))


class Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node('root')
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)

        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def parse(html):
    tree = Tree()
    tree.feed(html)
    tree.close()

    return tree.root


class Markdown:
    """One page's article as Markdown. Links and images are made absolute, and a link to
    another page of the site points at that page's Markdown twin."""

    def __init__(self, page_url):
        self.page_url = page_url

    def link(self, href):
        url = urljoin(self.page_url, href)
        site = urljoin(self.page_url, '/')

        # pages have a twin; files under _static, _images, _downloads do not
        if url.startswith(site) and '/_' not in url[len(site) - 1:]:
            url = re.sub(r'\.html(?=#|$)', '.md', url)

        return url

    def inline(self, node):
        if isinstance(node, str):
            return re.sub(r'\s+', ' ', node)

        if dropped(node):
            return ''

        tag = node.tag

        if tag == 'br':
            return '\n'

        if tag == 'img':
            return '![%s](%s)' % (self.alt(node), urljoin(self.page_url, node.attrs.get('src', '')))

        if tag in ('code', 'cite', 'kbd', 'tt', 'samp'):
            text = re.sub(r'\s+', ' ', node.text()).strip()
            return ('`%s`' % text) if text else ''

        inner = ''.join(self.inline(c) for c in node.children)

        if tag in ('strong', 'b', 'em', 'i') and inner.strip():
            # an asterisk of its own (**kwargs) or bare punctuation cannot carry emphasis
            if '*' in inner:
                return '`%s`' % inner.strip()

            if not re.search(r'\w', inner):
                return inner

            return ('**%s**' if tag in ('strong', 'b') else '*%s*') % inner.strip()

        if tag == 'a' and node.attrs.get('href') and inner.strip():
            href = node.attrs['href']

            # the source listing behind an object is not documentation
            if '_modules/' in href:
                return ''

            return '[%s](%s)' % (inner.strip(), self.link(href))

        return inner

    @staticmethod
    def alt(node):
        alt = node.attrs.get('alt', '')

        # Sphinx puts the path there when the source gave no text
        return '' if '/' in alt or alt.endswith(('.png', '.webp', '.jpg', '.svg')) else alt

    def paragraph(self, node):
        text = ''.join(self.inline(c) for c in node.children)
        return '\n'.join(line.strip() for line in text.split('\n')).strip()

    def code(self, node, language=''):
        text = node.text().strip('\n')
        return '```%s\n%s\n```' % (language, text)

    def table(self, node):
        rows = []

        def walk(n):
            for child in n.children:
                if isinstance(child, str):
                    continue

                if child.tag == 'tr':
                    rows.append([self.cell(c) for c in child.children
                                 if not isinstance(c, str) and c.tag in ('td', 'th')])
                else:
                    walk(child)

        walk(node)
        rows = [r for r in rows if r]

        if not rows:
            return ''

        width = max(len(r) for r in rows)
        rows = [r + [''] * (width - len(r)) for r in rows]
        lines = ['| ' + ' | '.join(rows[0]) + ' |', '|' + ' --- |' * width]
        lines += ['| ' + ' | '.join(r) + ' |' for r in rows[1:]]

        return '\n'.join(lines)

    def cell(self, node):
        text = ' '.join(b.replace('\n', ' ') for b in self.blocks(node))
        return re.sub(r'\s+', ' ', text).replace('|', '\\|').strip()

    def items(self, node, ordered):
        out = []
        n = 0

        for child in node.children:
            if isinstance(child, str) or child.tag != 'li':
                continue

            n += 1
            mark = '%d. ' % n if ordered else '- '
            body = '\n\n'.join(self.blocks(child)).split('\n')
            pad = ' ' * len(mark)
            out.append('\n'.join((mark if i == 0 else pad if line else '') + line
                                 for i, line in enumerate(body)))

        # items that are single lines make a tight list
        return ('\n' if all('\n' not in o for o in out) else '\n\n').join(out)

    def signature(self, node):
        text = re.sub(r'\s+', ' ', node.text()).strip()
        text = re.sub(r'\s*\[source\]\s*$', '', text).replace('\u2192', '->')

        return '```python\n%s\n```' % text

    def blocks(self, node):
        """The children of a node as a list of Markdown blocks."""
        out = []
        run = []

        def flush():
            text = '\n'.join(line.strip() for line in ''.join(run).split('\n')).strip()
            run.clear()

            if text:
                out.append(text)

        for child in node.children:
            if isinstance(child, str):
                run.append(self.inline(child))
                continue

            tag = child.tag
            classes = child.classes

            if 'k3d_plot' in classes or 'k3d_deferred' in classes:
                flush()
                out.append('*(an interactive 3D plot, on the HTML page)*')
                continue

            if dropped(child):
                continue

            if tag in ('h1', 'h2', 'h3', 'h4', 'h5', 'h6'):
                flush()
                out.append('#' * int(tag[1]) + ' ' + self.paragraph(child))
            elif tag == 'p':
                flush()
                text = self.paragraph(child)

                if 'admonition-title' in classes or 'rubric' in classes:
                    text = '**%s**' % text.rstrip(':').strip('*') if text else ''

                if text:
                    out.append(text)
            elif tag == 'pre':
                flush()
                out.append(self.code(child))
            elif tag == 'div' and any(c.startswith('highlight-') for c in classes):
                flush()
                name = [c for c in classes if c.startswith('highlight-')][0][10:]
                pre = child.find(lambda n: n.tag == 'pre')

                if pre is not None:
                    out.append(self.code(pre, LANGUAGES.get(name, name)))
            elif tag in ('ul', 'ol'):
                flush()
                text = self.items(child, tag == 'ol')

                if text:
                    out.append(text)
            elif tag == 'table':
                flush()
                text = self.table(child)

                if text:
                    out.append(text)
            elif tag == 'dl':
                flush()
                out.extend(self.definitions(child))
            elif tag == 'div' and ('admonition' in classes or 'versionadded' in classes
                                   or 'versionchanged' in classes or 'deprecated' in classes):
                flush()
                inner = '\n\n'.join(self.blocks(child))

                if inner:
                    out.append('\n'.join(('> ' + line) if line else '>' for line in inner.split('\n')))
            elif tag == 'blockquote':
                flush()
                out.extend(self.blocks(child))
            elif tag == 'hr':
                flush()
                out.append('---')
            elif tag in ('section', 'div', 'article', 'main', 'figure', 'figcaption', 'dd', 'dt',
                         'li', 'tbody', 'thead', 'details', 'summary', 'aside', 'nav', 'center'):
                flush()
                out.extend(self.blocks(child))
            else:
                run.append(self.inline(child))

        flush()

        return out

    def definitions(self, node):
        out = []
        fields = 'field-list' in node.classes

        for child in node.children:
            if isinstance(child, str):
                continue

            if child.tag == 'dt':
                if 'sig' in child.classes:
                    out.append(self.signature(child))
                else:
                    text = self.paragraph(child).rstrip(':').strip()

                    if text:
                        out.append('**%s**' % text.strip('*') + (':' if fields else ''))
            elif child.tag == 'dd':
                out.extend(self.blocks(child))

        return out


def article(html):
    """The page's own content, without the theme around it."""
    start = html.find('<article class="bd-article"')

    if start < 0:
        return None

    end = html.find('</article>', start)

    return html[start:end if end > 0 else len(html)]


def to_markdown(html, page_url):
    body = article(html)

    if body is None:
        return None

    text = '\n\n'.join(Markdown(page_url).blocks(parse(body)))
    text = re.sub(r'\n{3,}', '\n\n', text).strip()

    return text + '\n' if text else None


def summary(markdown, limit=160):
    """The first sentence of the page's first paragraph."""
    # listings go first: a blank line inside one would pass for a paragraph break
    for block in re.sub(r'```.*?```', '', markdown, flags=re.S).split('\n\n')[1:]:
        block = block.strip()

        # a heading, a listing, a list, a picture, or a line that only announces one
        if not block or block.startswith(('#', '|', '>', '-', '!', '**', '[!', '*(', 'Bases:')):
            continue

        if block.endswith(':') and '. ' not in block:
            continue

        text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', block)
        text = re.sub(r'[*`]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()
        cut = re.match(r'(.+?[.!?])(\s|$)', text)
        text = cut.group(1) if cut else text

        if len(text) > limit:
            text = text[:limit].rsplit(' ', 1)[0] + '...'

        return text

    return ''


def title_of(markdown, fallback):
    first = markdown.split('\n', 1)[0]

    return re.sub(r'[*`]', '', first[2:]).strip() if first.startswith('# ') else fallback


def export(outdir, docnames, baseurl, release, log=print):
    """Write the Markdown twins and both llms files into a finished HTML build.

    docnames come in reading order. Every page is read from the output directory, so a
    build that rewrote six pages still describes all of them."""
    baseurl = baseurl.rstrip('/') + '/'
    pages = []

    for docname in docnames:
        path = os.path.join(outdir, *docname.split('/')) + '.html'

        if not os.path.isfile(path):
            continue

        with open(path, encoding='utf-8') as f:
            markdown = to_markdown(f.read(), baseurl + docname + '.html')

        if not markdown:
            continue

        with open(path[:-5] + '.md', 'w', encoding='utf-8', newline='\n') as f:
            f.write(markdown)

        pages.append((docname, title_of(markdown, docname), summary(markdown), markdown))

    pages.sort(key=lambda p: p[0] != FIRST)

    index = [
        '# K3D-jupyter',
        '',
        '> K3D-jupyter %s is a Python package for 3D plots in Jupyter (JupyterLab, Notebook, '
        'Colab, VS Code) and in stand-alone HTML files: point clouds, meshes, lines, vectors, '
        'volumes, voxels, isosurfaces and text, drawn with WebGPU. Install with `pip install '
        'k3d`, import as `k3d`.' % release,
        '',
        'Every page of this documentation has a Markdown twin: replace `.html` with `.md`. '
        'The whole documentation in one file: [llms-full.txt](%sllms-full.txt).' % baseurl,
    ]
    listed = set()

    for name, belongs in SECTIONS:
        chosen = [p for p in pages if p[0] not in listed and belongs(p[0])]

        if not chosen:
            continue

        index += ['', '## ' + name, '']

        for docname, title, text, _ in chosen:
            listed.add(docname)
            index.append('- [%s](%s%s.md)%s' % (title, baseurl, docname, ': ' + text if text else ''))

    with open(os.path.join(outdir, 'llms.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(index) + '\n')

    full = ['# K3D-jupyter %s: the whole documentation' % release, '',
            'Source: %s. Pages are separated by a line of dashes and start with their address.' % baseurl]

    for docname, _, _, markdown in pages:
        # the page's own headings go one level down, under the title of the whole file
        body = demote_outside_code(markdown)
        full += ['', '---', '', 'Page: %s%s.md' % (baseurl, docname), '', body.rstrip()]

    with open(os.path.join(outdir, 'llms-full.txt'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(full) + '\n')

    log('llms: %d Markdown pages, llms.txt, llms-full.txt (%d kB)'
        % (len(pages), len('\n'.join(full).encode('utf-8')) // 1024))

    return pages


def demote_outside_code(markdown):
    # not inside code: a comment line of a listing is no heading
    out = []
    fenced = False

    for line in markdown.split('\n'):
        if line.lstrip('> ').startswith('```'):
            fenced = not fenced
        elif not fenced and re.match(r'#{1,5} ', line):
            line = '#' + line

        out.append(line)

    return '\n'.join(out)


def reading_order(env):
    """Documents in the order of the table of contents, the rest after them."""
    seen = []

    def visit(docname):
        if docname in seen:
            return

        seen.append(docname)

        for child in env.toctree_includes.get(docname, ()):
            visit(child)

    visit(env.config.root_doc)

    return seen + sorted(d for d in env.found_docs if d not in seen)


def on_page(app, pagename, templatename, context, doctree):
    # tells a reader of the HTML where the plain text of the same page is
    if doctree is not None and app.config.html_baseurl:
        context['metatags'] = context.get('metatags', '') + (
            '\n<link rel="alternate" type="text/markdown" href="%s%s.md" />'
            % (app.config.html_baseurl.rstrip('/') + '/', pagename)
        )


def on_finished(app, exception):
    if exception is not None or app.builder.format != 'html':
        return

    from sphinx.util import logging

    export(app.outdir, reading_order(app.env), app.config.html_baseurl or '/', app.config.release,
           log=logging.getLogger(__name__).info)


def setup(app):
    app.connect('html-page-context', on_page)
    app.connect('build-finished', on_finished)

    return {'parallel_read_safe': True, 'parallel_write_safe': True}


if __name__ == '__main__':
    # python llms.py <html dir> [base url] [release]: the same export over a build on disk
    root = sys.argv[1]
    found = []

    for folder, _, files in os.walk(root):
        relative = os.path.relpath(folder, root).replace(os.sep, '/')

        if relative.startswith('_') or '/_' in relative:
            continue

        for name in sorted(files):
            if name.endswith('.html'):
                found.append(name[:-5] if relative == '.' else relative + '/' + name[:-5])

    export(root, sorted(found), sys.argv[2] if len(sys.argv) > 2 else 'https://k3d-jupyter.org/',
           sys.argv[3] if len(sys.argv) > 3 else '')
