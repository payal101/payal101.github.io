# payal101.github.io

A small Jekyll blog hosted with GitHub Pages.

## Add a blog post

1. Create a Markdown file in `_posts` named `YYYY-MM-DD-short-title.md`. The date in the filename is required for Jekyll to publish it.
2. Start the file with this front matter, then write the post below it:

   ```yaml
   ---
   layout: post
   title: "Your post title"
   date: 2026-11-28
   permalink: /short-title/
   ---
   ```

3. Write the article in Markdown. For display equations, put `$$` on its own line before and after the equation, and keep the equation content together between those delimiters. Pair each `\left` with a matching `\right`.
4. Put images in `assets/images/` and link them like `![Description](/assets/images/figure.png)`. Put notebooks or other code files in `assets/code/`.
5. Commit and push the change to `main`. GitHub Pages will rebuild the site automatically.

To edit the existing article, update `_posts/2026-11-28-bayesian-linear-regression.md`.
