/**
 * Shared sidebar for Great Docs
 *
 * A long reference sidebar is written once to a copy of this script instead
 * of into every page that shows it (see `share-sidebars.py`). Each of those
 * pages keeps Quarto's short sidebar and loads the script from inside it:
 *
 *   <script src="gd-sidebar-reference.js" data-page="reference/a.html"></script>
 *
 * The script runs while the page loads, before the scripts that read the
 * sidebar, and replaces the short sidebar with the full one as Quarto renders
 * it on the page: links rebased to the page, the page's own link marked as
 * current and the sections around it open.
 *
 * Quarto 1 writes sidebar links from the site root (`../reference/a.html`);
 * Quarto 2 (experimental) writes them from the page (`a.html`) and marks up
 * collapsed sections a little differently. The script reads both.
 *
 * `share-sidebars.py` replaces the `GD_SHARED_SIDEBAR` placeholder with
 * `{"template": <the page the sidebar was rendered on>, "nav": <its HTML>}`.
 */
(function (sidebar) {
  "use strict";

  var UL_TAG = /<(\/?)ul(?:\s[^>]*)?>/g;
  var UL_COLLAPSED =
    '<ul id="([^"]+)"(?: aria-labelledby="[^"]*")?' +
    ' class="collapse list-unstyled sidebar-section depth\\d+ ?">';
  var LINK = /(\s(?:href|src)=")([^"]*)/g;
  var NOT_RELATIVE = /^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|[\/#?])/;

  function escapeRegExp(text) {
    return text.replace(/[.*+?^${}()|[\]\\/]/g, "\\$&");
  }

  /** The prefix Quarto gives links on a page to reach the site root */
  function offset(page) {
    var depth = page.split("/").length - 1;
    return depth ? new Array(depth + 1).join("../") : "./";
  }

  function dirname(page) {
    var slash = page.lastIndexOf("/");
    return slash === -1 ? "" : page.slice(0, slash);
  }

  /** The segments of a relative path with `.` and `..` resolved */
  function segments(path) {
    var parts = [];
    path.split("/").forEach(function (part) {
      if (part === "" || part === ".") return;
      if (part === ".." && parts.length && parts[parts.length - 1] !== "..") {
        parts.pop();
      } else {
        parts.push(part);
      }
    });
    return parts;
  }

  /** The relative path from directory `start` to `path`, as `posixpath.relpath` gives it */
  function relpath(path, start) {
    var to = segments(path);
    var from = segments(start);
    var common = 0;
    while (common < to.length && common < from.length && to[common] === from[common]) {
      common++;
    }
    var parts = [];
    for (var i = common; i < from.length; i++) parts.push("..");
    return parts.concat(to.slice(common)).join("/") || ".";
  }

  /** Point the links of a sidebar taken from page `source` at page `target` */
  function rebase(nav, source, target) {
    var from = offset(source);
    var to = offset(target);
    var sourceDir = dirname(source);
    var targetDir = dirname(target);
    return nav.replace(LINK, function (match, attribute, url) {
      if (url.indexOf(from) === 0) return attribute + to + url.slice(from.length);
      if (sourceDir === targetDir || !url || NOT_RELATIVE.test(url)) return match;
      // A link from the page, as Quarto 2 writes it
      var parts = /^([^#?]*)(.*)$/.exec(url);
      var path = parts[1];
      var moved = relpath(sourceDir ? sourceDir + "/" + path : path, targetDir);
      return attribute + moved + (/\/$/.test(path) ? "/" : "") + parts[2];
    });
  }

  /** Open a collapsed sidebar section, as Quarto does around the current page */
  function expand(nav, sectionId) {
    var id = escapeRegExp(sectionId);
    nav = nav.replace(
      new RegExp(
        '(<ul id="' +
          id +
          '"(?: aria-labelledby="[^"]*")? class="collapse list-unstyled sidebar-section' +
          ' depth\\d+) ?">'
      ),
      '$1 show">'
    );
    return nav.replace(
      new RegExp(
        '(class="[^"]*?) collapsed(" data-bs-toggle="collapse" data-bs-target="#' +
          id +
          '"\\s+(?:role="navigation"|aria-controls="' +
          id +
          '") aria-expanded=)"false"',
        "g"
      ),
      '$1$2"true"'
    );
  }

  /** The template's sidebar as Quarto renders it on `page` */
  function forPage(nav, template, page) {
    nav = rebase(nav, template, page);
    var prefix = offset(page);
    var targets = [prefix + page, page.slice(page.lastIndexOf("/") + 1)];
    if (/\/index\.html$/.test(page)) {
      targets.push(prefix + page.slice(0, -"index.html".length));
    }
    var link = new RegExp(
      '<a href="(?:' +
        targets.map(escapeRegExp).join("|") +
        ')" class="sidebar-item-text sidebar-link(?=")'
    ).exec(nav);
    if (link === null) return nav;
    var linkEnd = link.index + link[0].length;

    // The sections that hold the link, and the link's own section if it has one
    var openSections = [];
    var before = nav.slice(0, link.index);
    var tag;
    while ((tag = UL_TAG.exec(before)) !== null) {
      if (tag[1]) {
        openSections.pop();
      } else {
        openSections.push(tag[0]);
      }
    }
    var nextItem = nav.indexOf("<li", linkEnd);
    var own = new RegExp(UL_COLLAPSED).exec(
      nav.slice(linkEnd, nextItem === -1 ? nav.length : nextItem)
    );

    nav = nav.slice(0, linkEnd) + " active" + nav.slice(linkEnd);
    var collapsed = [];
    openSections.forEach(function (section) {
      var match = new RegExp("^" + UL_COLLAPSED).exec(section);
      if (match) collapsed.push(match[1]);
    });
    if (own) collapsed.push(own[1]);
    collapsed.forEach(function (sectionId) {
      nav = expand(nav, sectionId);
    });
    return nav;
  }

  var script = document.currentScript;
  var element = script && script.parentNode;
  if (!element || element.id !== "quarto-sidebar") return;
  element.innerHTML = forPage(sidebar.nav, sidebar.template, script.getAttribute("data-page"));
})({"template": "reference/mcp/gd-sidebar-mcp-reference.html", "nav": "\n    <div class=\"sidebar-menu-container\"> \n    <ul class=\"list-unstyled mt-1\">\n        <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/index.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">MCP Index</span></a>\n  </div>\n</li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-1\" aria-controls=\"quarto-sidebar-section-1\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-1-label\">Data Management</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-1\" aria-labelledby=\"quarto-sidebar-section-1-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/load_dataframe.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">load_dataframe</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/list_available_backends.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">list_available_backends</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/list_loaded_dataframes.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">list_loaded_dataframes</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/delete_dataframe.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">delete_dataframe</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-2\" aria-controls=\"quarto-sidebar-section-2\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-2-label\">Data Analysis</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-2\" aria-labelledby=\"quarto-sidebar-section-2-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/profile_dataframe.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">profile_dataframe</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-3\" aria-controls=\"quarto-sidebar-section-3\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-3-label\">Validation</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-3\" aria-labelledby=\"quarto-sidebar-section-3-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/list_active_validators.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">list_active_validators</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/delete_validator.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">delete_validator</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/create_validator.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">create_validator</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/add_validation_step.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">add_validation_step</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/apply_validation_template.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">apply_validation_template</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/get_validation_step_output.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">get_validation_step_output</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/interrogate_validator.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">interrogate_validator</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-4\" aria-controls=\"quarto-sidebar-section-4\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-4-label\">Table Visualization</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-4\" aria-labelledby=\"quarto-sidebar-section-4-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/preview_table.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">preview_table</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/missing_values_table.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">missing_values_table</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/column_summary_table.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">column_summary_table</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-5\" aria-controls=\"quarto-sidebar-section-5\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-5-label\">AI &amp; Assistant</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-5\" aria-labelledby=\"quarto-sidebar-section-5-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/draft_validation_plan.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">draft_validation_plan</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/validation_assistant.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">validation_assistant</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-6\" aria-controls=\"quarto-sidebar-section-6\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-6-label\">Reference &amp; Management</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-6\" aria-labelledby=\"quarto-sidebar-section-6-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/server_health_check.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">server_health_check</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/get_pointblank_api_reference.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">get_pointblank_api_reference</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n        <li class=\"sidebar-item sidebar-item-section\">\n      <div class=\"sidebar-item-container\"> \n            <button type=\"button\" class=\"sidebar-item-text sidebar-item-toggle sidebar-link text-start\" data-bs-toggle=\"collapse\" data-bs-target=\"#quarto-sidebar-section-7\" aria-controls=\"quarto-sidebar-section-7\" aria-expanded=\"true\">\n <span class=\"menu-text\" id=\"quarto-sidebar-section-7-label\">Prompts</span><i class=\"bi bi-chevron-right\" aria-hidden=\"true\"></i></button>\n      </div>\n      <ul id=\"quarto-sidebar-section-7\" aria-labelledby=\"quarto-sidebar-section-7-label\" class=\"collapse list-unstyled sidebar-section depth1 show\">  \n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/prompt_prompt_load_dataframe.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">prompt_load_dataframe</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/prompt_prompt_create_validator.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">prompt_create_validator</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/prompt_prompt_add_validation_step_example.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">prompt_add_validation_step_example</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/prompt_prompt_get_validation_step_output.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">prompt_get_validation_step_output</span></a>\n  </div>\n</li>\n          <li class=\"sidebar-item\">\n  <div class=\"sidebar-item-container\"> \n  <a href=\"../../reference/mcp/prompt_prompt_interrogate_validator.html\" class=\"sidebar-item-text sidebar-link\">\n <span class=\"menu-text\">prompt_interrogate_validator</span></a>\n  </div>\n</li>\n      </ul>\n  </li>\n    </ul>\n    </div>\n"});
