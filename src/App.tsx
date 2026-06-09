import "./index.css";

import React, { useRef, useState } from "react";

import "@arcgis/map-components/components/arcgis-map";
import "@arcgis/map-components/components/arcgis-zoom";
import "@arcgis/map-components/components/arcgis-legend";
import "@arcgis/map-components/components/arcgis-search";
import "@arcgis/map-components/components/arcgis-expand";

import "@esri/calcite-components/dist/components/calcite-button";

import "@arcgis/ai-components/components/arcgis-assistant";
import "@arcgis/ai-components/components/arcgis-assistant-agent";
import "@arcgis/ai-components/components/arcgis-assistant-navigation-agent";
import "@arcgis/ai-components/components/arcgis-assistant-data-exploration-agent";

import type { ArcgisMap } from "@arcgis/map-components/components/arcgis-map";

import WebMap from "@arcgis/core/WebMap.js";
import MapView from "@arcgis/core/views/MapView.js";

import { ServiceMaintenanceAgent } from "./maintenanceAgent";
import { RMAStateAgent } from "./ward311Agent";
import { ClassificationChartAgent } from "./classificationChartAgent";
import { HighPriorityAgent } from "./highPriorityAgent.ts";

function App(): React.JSX.Element {
  const mapRef = useRef(
    new WebMap({
      portalItem: {
        id: "b01aaa3e6ce64daa8957ff1216326f66",
      },
    })
  );

  const [mapView, setMapView] = useState<MapView | null>(null);
  const [active, setActive] = useState(false);

  const handleViewReady = (event: CustomEvent): void => {
    const viewElement = event.target as ArcgisMap;
    const view = viewElement.view;
    setMapView(view);
  };

  const handleSubmit = (event: CustomEvent): void => {
    console.log("arcgis submit: ", event.detail);
    if (!active) {
      setActive(true);
    }
  };

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="app-header-brand">
          <img
            className="app-header-logo"
            src="https://www.usda.gov/themes/custom/usda_uswds/img/usda-symbol.svg"
            alt="USDA logo"
          />
          <h1>Welcome to USDA RMA Hotline Application</h1>
        </div>
      </header>

      {/* Main content */}
      <div className={`main-content ${active ? "active-mode" : "landing-mode"}`}>
        {/* Map */}
        <div className="map-area">
          <arcgis-map id="main-map" map={mapRef.current} onarcgisViewReadyChange={handleViewReady}>
            <arcgis-zoom slot="top-left"></arcgis-zoom>
            <arcgis-expand
              slot="top-left"
              expandIcon="search"
              collapseIcon="close"
              tooltip="Search"
              label="Search"
            >
              <arcgis-search></arcgis-search>
            </arcgis-expand>
            <arcgis-expand
              slot="top-left"
              expandIcon="legend"
              collapseIcon="close"
              tooltip="Legend"
              label="Legend"
            >
              <arcgis-legend heading="Map legend"></arcgis-legend>
            </arcgis-expand>
          </arcgis-map>
        </div>

        {/* Chat */}
        <div className="chat-area">
          {mapView && (
            <arcgis-assistant
              reference-element="#main-map"
              heading="USDA RMA Fraud Reports"
              description="Explore USDA RMA fraud reports and submit new reports."
              entryMessage="Use the assistant to submit new USDA RMA fraud reports or explore existing reports by state and classification."
              suggestedPrompts={active ? [] : [
                "How many RMA fraud reports are in each state?",
                "Show me a chart of RMA fraud report types",
                "What types of fraud reports are most common in Iowa?",
                "Show me high priority RMA fraud reports",
              ]}
              onarcgisSubmit={handleSubmit}
            >
              <arcgis-assistant-navigation-agent></arcgis-assistant-navigation-agent>
              <arcgis-assistant-agent
                agent={HighPriorityAgent}
                context={{ mapView }}
              ></arcgis-assistant-agent>
              <arcgis-assistant-agent
                agent={ServiceMaintenanceAgent}
                context={{ mapView }}
              ></arcgis-assistant-agent>
              <arcgis-assistant-agent
                agent={RMAStateAgent}
                context={{ mapView }}
              ></arcgis-assistant-agent>
              <arcgis-assistant-agent
                agent={ClassificationChartAgent}
                context={{ mapView }}
              ></arcgis-assistant-agent>
              <arcgis-assistant-data-exploration-agent></arcgis-assistant-data-exploration-agent>
              <calcite-button
                slot="footer-content"
                label="Clear map graphics"
                icon-start="clear-selection"
                onClick={() => { mapView?.graphics.removeAll(); }}
              >
                Clear map graphics
              </calcite-button>
            </arcgis-assistant>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;
