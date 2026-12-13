// Load the previews on demand. Only an open interactive view needs WebAssembly.
const root = document.querySelector("#catalogue");
const platform = root.querySelector("select");
const search = root.querySelector("input");
const groups = root.querySelector(".groups");
const status = root.querySelector("[role=status]");
const tiles = root.querySelector(".tiles");
const dialog = root.querySelector("dialog");
const stage = dialog.querySelector(".stage");
const actions = dialog.querySelector(".actions");
const labels = {
  projects: "Sample layouts",
  schematics: "Schematics",
  cells: "Cells",
  models: "Models",
};
const params = new URLSearchParams(location.search);
let category = Object.hasOwn(labels, params.get("group")) ? params.get("group") : "projects";
const entries = [];

function button(parent, text, onClick) {
  const element = document.createElement("button");
  element.textContent = text;
  element.addEventListener("click", onClick);
  parent.append(element);
  return element;
}

function link(text, url, download = false) {
  const element = document.createElement("a");
  element.textContent = text;
  element.href = url;
  if (download) element.download = "";
  actions.append(element);
}

function inspect({ id, label, group, name, path, hasModel }) {
  const title = label + " / " + name;
  dialog.querySelector("strong").textContent = title;
  actions.replaceChildren();

  function show(src, interactive = false) {
    const view = document.createElement(interactive ? "iframe" : "img");
    view.title = title;
    if (!interactive) view.alt = title;
    view.src = src;
    stage.replaceChildren(view);
  }

  const image = path + ".png";
  show(image);
  if (group !== "models") {
    const layout = path.slice("../kwasm/".length) + ".gds";
    button(actions, "Explore layers", () => show("../kwasm/viewer_" + id + ".html?url=" + layout, true));
    button(actions, "Preview", () => show(image));
    if (hasModel) {
      button(actions, "Model plot", () => show("../models/" + id + "/" + name + ".png"));
    }
    link("Download GDS", path + ".gds", true);
  }
  if (group === "schematics") link("Download schematic", path + ".gsch", true);
  if (group === "projects" || group === "schematics") {
    link("Sample project", "https://github.com/gdsfactory/cspdk/tree/main/cspdk--sample-projects/cspdk." + id + "--public--project");
  } else {
    link(group === "cells" ? "Cell reference" : "Model reference", "../" + group + "_" + id + "/#" + name.toLowerCase());
  }
  link("Full image", image);
  dialog.showModal();
}

function render() {
  // Preserve filters when readers return from a reference page.
  for (const [key, value] of Object.entries({ group: category, platform: platform.value, q: search.value })) {
    if (value) params.set(key, value);
    else params.delete(key);
  }
  history.replaceState(null, "", "?" + params + location.hash);
  const words = search.value.trim().toLowerCase().split(/\s+/);
  const matches = entries.filter(item =>
    (!platform.value || item.id === platform.value) &&
    words.every(word => item.key.includes(word))
  );
  for (const tab of groups.children) {
    const group = tab.dataset.group;
    tab.textContent = labels[group] + " · " + matches.filter(item => item.group === group).length;
    tab.setAttribute("aria-pressed", String(group === category));
  }

  const results = matches.filter(item => item.group === category);
  status.textContent = results.length
    ? category === "models" ? "Select a plot to enlarge it or open the model reference."
      : "Select a layout to inspect its layers or download the GDS file."
    : "No matches. Try another category or clear the filters.";
  tiles.replaceChildren();
  for (const item of results) {
    const tile = button(tiles, "", () => inspect(item));
    const image = new Image();
    image.alt = "";
    image.loading = "lazy";
    image.src = item.path + ".png";
    const caption = document.createElement("span");
    const label = document.createElement("b");
    label.textContent = item.label;
    caption.append(label, item.name);
    tile.append(image, caption);
  }
}

async function start() {
  const response = await fetch("../kwasm/browser.json");
  if (!response.ok) throw new Error(response.statusText);
  const catalogue = await response.json();
  for (const [id, data] of Object.entries(catalogue)) {
    platform.add(new Option(data.label, id));
    const folders = {
      projects: "../kwasm/samples/" + id + "/projects/",
      schematics: "../kwasm/samples/" + id + "/schematics/",
      cells: "../kwasm/gds/" + id + "/",
      models: "../models/" + id + "/",
    };
    for (const [group, folder] of Object.entries(folders)) {
      for (const name of data[group]) {
        entries.push({
          id, group, name,
          label: data.label,
          path: folder + name,
          key: [name, id, data.label].join(" ").toLowerCase(),
          hasModel: group === "cells" && data.models.includes(name),
        });
      }
    }
  }
  for (const group of Object.keys(labels)) {
    button(groups, labels[group], () => {
      category = group;
      render();
    }).dataset.group = group;
  }
  if (Object.hasOwn(catalogue, params.get("platform"))) platform.value = params.get("platform");
  search.value = params.get("q") || "";
  search.addEventListener("input", render);
  platform.addEventListener("change", render);
  dialog.querySelector("button").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => stage.replaceChildren());
  render();
}

start().catch(error => {
  status.textContent = "The layout catalogue could not load. Reload this page or use the Reference section.";
  console.error(error);
});
