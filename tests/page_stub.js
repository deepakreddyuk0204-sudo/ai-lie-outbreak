// Just enough of a browser for dashboard.html's script to run under `jsc`. Nothing is drawn or measured.
var WIDTH = 900, TOP = 0, store = {};
function Node(tag) { this.tagName = tag; this.children = []; this.attrs = {}; this.style = {}; this._t = ""; this.value = ""; this.namespaceURI = "svg"; }
Node.prototype.appendChild = function (c) { this.children.push(c); return c; };
Node.prototype.append = function (...all) { all.forEach(c => this.children.push(c)); };
Node.prototype.setAttribute = function (k, v) { this.attrs[k] = String(v); };
Node.prototype.getAttribute = function (k) { return k in this.attrs ? this.attrs[k] : null; };
Node.prototype.addEventListener = function () {};
Node.prototype.getBoundingClientRect = function () { return {width: WIDTH, top: TOP}; };
Object.defineProperty(Node.prototype, "textContent", {
  get() { return this._t + this.children.map(c => c.textContent).join(""); },
  set(v) { this._t = String(v); this.children = []; }
});
var document = {
  getElementById: id => store[id] || (store[id] = new Node(id)), createElement: t => new Node(t),
  createElementNS: (ns, t) => new Node(t), createTextNode: t => new Node("#text"), body: new Node("body"),
  addEventListener() {}
};
var window = {matchMedia: () => ({matches: false}), addEventListener() {}}, location = {search: ""};
var history = {replaceState() {}};
function ResizeObserver() { this.observe = () => {}; }
function fetch() { return new Promise(() => {}); }
