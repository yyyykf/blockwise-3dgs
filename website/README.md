# Blockwise 3DGS project site

[English](https://yyyykf.github.io/blockwise-3dgs/) · [简体中文](https://yyyykf.github.io/blockwise-3dgs/zh/)

The two homepages and six static guides share a header, footer and stylesheet. Guide text lives in paired English and Chinese templates under `website/guides/`. The densification calculator reads the release schedule at build time. The Python builder reads the published scene and view metrics in `results/` and copies the twelve original SmallCity PNGs. Canvas drawings illustrate the method. They are separate from the reconstructed images.

## Local preview

Run from the repository root with Python 3.10 or newer. The build uses only standard-library modules.

```bash
python website/build.py build/blockwise-3dgs
python -m http.server 8080 --bind 127.0.0.1 --directory build
```

Run `python -m unittest tests.test_website` to validate internal links, canonical URLs, language pairs and both sitemap formats.

Visit [the local English page](http://127.0.0.1:8080/blockwise-3dgs/) and [the Chinese page](http://127.0.0.1:8080/blockwise-3dgs/zh/). Check both baseline choices, the four views, keyboard controls, full-frame mode and the links between language versions. A fragment such as `#pass1_0984` opens a specific camera.

## Publish a revision

GitHub Pages serves the root of the `gh-pages` branch. A commit to `main` updates the source only. To publish a reviewed version, build into a clean checkout of that branch. Use an empty target path outside the source checkout for the initial clone.

```bash
git clone --single-branch --branch gh-pages https://github.com/yyyykf/blockwise-3dgs.git ../blockwise-pages
python website/build.py ../blockwise-pages
git -C ../blockwise-pages status --short
git -C ../blockwise-pages diff --stat
```

Review the generated files, commit them on `gh-pages` and push that branch. Check the [deployment run](https://github.com/yyyykf/blockwise-3dgs/actions) and both pages after deployment. For a fork, set `BASE` and `REPO` in `build.py` to the public project and repository URLs before building. These values determine the canonical URLs, language alternates, source links and [sitemap](https://yyyykf.github.io/blockwise-3dgs/sitemap.xml).

## Search Console

Every build writes the same eight canonical URLs to `sitemap.xml` and `sitemap.txt`. The plain text version provides an alternate fetch path for Search Console. Keep the existing Google verification file in the project root on the deployment branch. The builder leaves unrelated files untouched. Check the project URL-prefix property after deployment. A successful submission alone does not confirm discovery or indexing.
