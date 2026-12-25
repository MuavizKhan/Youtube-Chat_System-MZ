const assert=require("node:assert/strict");
const test=require("node:test");
const {parseModernPanelTranscript}=require("../chrome-extension/modern_panel_parser.js");
function row(timestamp,text,seek){return {macroMarkersPanelItemViewModel:{item:{timelineItemViewModel:{
 timestamp:{simpleText:timestamp},
 ...(seek===undefined?{}:{onTap:{innertubeCommand:{watchEndpoint:{startTimeSeconds:seek}}}}),
 contentItems:[{transcriptSegmentViewModel:{simpleText:text}}]
}}}};}
function response() {
    return {
        content: {
            engagementPanelSectionListRenderer: {
                content: {
                    sectionListRenderer: {
                        contents: [
                            {
                                itemSectionRenderer: {
                                    header: {
                                        macroMarkersPanelItemViewModel: {
                                            item: {
                                                timelineChapterViewModel: { title: "Opening" }
                                            }
                                        }
                                    }
                                }
                            },
                            {
                                itemSectionRenderer: {
                                    contents: [
                                        row("0:00", "Intro.", 0),
                                        row("15:00", "Main discussion.", 900),
                                        row("31:40", "Conclusion.", 1900)
                                    ]
                                }
                            }
                        ]
                    }
                }
            }
        }
    };
}
function context(overrides={}){return {expected_video_id:"AbCdEfGhIjK",selected_video_id:"AbCdEfGhIjK",
 selected_track_vss_id:".ar",selected_track_evidence:[],selected_track_metadata_proven:false,
 requested_track:{language_code:"ar",kind:"standard",vss_id:".ar"},video_duration_seconds:2000,...overrides};}
test("parses item-owned timestamps and skips chapter-only headers",()=>{
 const p=parseModernPanelTranscript(response(),context());
 assert.deepEqual(p.snippets.map(x=>x.start),[0,900,1900]);
 assert.deepEqual(p.snippets.map(x=>x.duration),[0,0,0]);
 assert.equal(p.browser_diagnostic.timestamp_source,"timelineItemViewModel.timestamp");
 assert.equal(p.browser_diagnostic.chapter_headers_skipped,1);
 assert.equal(p.browser_diagnostic.final_coverage,0.95);
});
test("rejects item timestamp and seek mismatch",()=>{
 const d=response();d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents[0].macroMarkersPanelItemViewModel.item.timelineItemViewModel.onTap.innertubeCommand.watchEndpoint.startTimeSeconds=7;
 assert.throws(()=>parseModernPanelTranscript(d,context()),e=>e.errorCode==="TRANSCRIPT_PANEL_TIMING_MISMATCH");
});
test("rejects wrong video or track",()=>{
 assert.throws(()=>parseModernPanelTranscript(response(),context({selected_video_id:"ZyXwVuTsRqP"})),e=>e.errorCode==="TRANSCRIPT_PANEL_VIDEO_MISMATCH");
 assert.throws(()=>parseModernPanelTranscript(response(),context({selected_track_vss_id:".en"})),e=>e.errorCode==="TRANSCRIPT_PANEL_TRACK_MISMATCH");
});
test("rejects panel coverage below 95 percent",()=>{
 const d=response();const last=d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents[2].macroMarkersPanelItemViewModel.item.timelineItemViewModel;
 last.timestamp.simpleText="29:00";last.onTap.innertubeCommand.watchEndpoint.startTimeSeconds=1740;
 assert.throws(()=>parseModernPanelTranscript(d,context()),e=>e.errorCode==="TRANSCRIPT_PANEL_INCOMPLETE");
});
test("rejects continuation-bearing response",()=>{
 const d=response();d.content.engagementPanelSectionListRenderer.content.sectionListRenderer.contents[1].itemSectionRenderer.contents.push({continuationItemRenderer:{continuationEndpoint:{token:"next"}}});
 assert.throws(()=>parseModernPanelTranscript(d,context()),e=>e.errorCode==="TRANSCRIPT_PANEL_INCOMPLETE");
});
test("accepts panel-owned language and kind proof",()=>{
 const e=[{language_code:"ar",track_kind:"standard",source:"selected_track_node"}];
 const p=parseModernPanelTranscript(response(),context({selected_track_evidence:e,selected_track_metadata_proven:true}));
 assert.equal(p.browser_diagnostic.track_identity_source,"modern_panel_selected_language_and_kind");
});
