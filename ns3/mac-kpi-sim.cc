/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Copyright (c) 2026 Pawan Kumar Pant
 *
 * This program is free software; you can redistribute it and/or modify it under
 * the terms of the GNU General Public License version 2 as published by the
 * Free Software Foundation (same licence as ns-3). See the LICENSE file.
 *
 * mac-kpi-sim.cc -- NS-3 (v3.46) scenario generator for the MAC-layer KPI
 * classification benchmark (single BSS, IEEE 802.11n/ac/ax, uplink UDP CBR).
 *
 * One invocation = one simulation run (one configuration x one seed).
 * Output: one CSV row per 1-s observation window after the warm-up.
 *
 * Parameters follow Table 2 of the manuscript. Operational definitions of the
 * per-window features (see README.md, "Feature definitions"):
 *   thr_frac   bytes received at the AP sink in the window * 8 / PHY rate
 *   loss_rate  1 - (packets received at sink) / (packets sent by all apps)
 *   retx       failed PPDU attempts at the STAs (Mpdu/PsduResponseTimeout) / N [per STA]
 *   mpdu_fail  failed MPDUs (MacTxDataFailed, counts every MPDU of a failed A-MPDU) / N
 *   coll       AP PHY reception failures (RxError) / N               [per STA]
 *   cu_pct     % of the window in which the AP PHY is not IDLE (CCA busy, RX, TX)
 *   cw_mean    mean of the BE contention-window values traced at the STAs
 *   rssi, snr  mean over STAs of the per-STA mean signal / SNR seen at the AP
 *
 * Usage example:
 *   ./ns3 run "mac-kpi-sim --standard=ax --nSta=20 --load=0.5 --seed=1 --out=run.csv"
 */
#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/wifi-module.h"
#include "ns3/ampdu-subframe-header.h"
#include "ns3/wifi-mpdu.h"
#include "ns3/wifi-psdu.h"

#include <fstream>
#include <map>
#include <numeric>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("MacKpiSim");

namespace
{
struct Window
{
    uint64_t rxBytes = 0, rxPkts = 0, txPkts = 0, macFail = 0, rxErr = 0, txFail = 0;
    double busy = 0.0;                           // seconds the AP PHY is not idle
    double cwSum = 0.0;
    uint64_t cwN = 0;
    std::map<Mac48Address, std::pair<double, uint64_t>> sig, snr;  // per-STA sums
};

std::vector<Window> g_w;
double g_warm = 1.0;
int g_nWin = 14;

int
WinIdx(double t)
{
    if (t < g_warm)
    {
        return -1;
    }
    int k = static_cast<int>(t - g_warm);
    return (k >= 0 && k < g_nWin) ? k : -1;
}

void
OnSinkRx(Ptr<const Packet> p, const Address&)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k >= 0)
    {
        g_w[k].rxBytes += p->GetSize();
        g_w[k].rxPkts++;
    }
}

void
OnAppTx(Ptr<const Packet>)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k >= 0)
    {
        g_w[k].txPkts++;
    }
}

void
OnMacTxDataFailed(Mac48Address)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k >= 0)
    {
        g_w[k].macFail++;
    }
}

// A transmitted PPDU whose Ack / BlockAck did not arrive: one failed attempt -> retransmission.
void
OnMpduTimeout(uint8_t, Ptr<const WifiMpdu>, const WifiTxVector&)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k >= 0)
    {
        g_w[k].txFail++;
    }
}

void
OnPsduTimeout(uint8_t, Ptr<const WifiPsdu>, const WifiTxVector&)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k >= 0)
    {
        g_w[k].txFail++;
    }
}

void
OnApRxError(Ptr<const Packet>, double)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k >= 0)
    {
        g_w[k].rxErr++;
    }
}

void
OnCw(uint32_t cw, uint8_t)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k >= 0)
    {
        g_w[k].cwSum += cw;
        g_w[k].cwN++;
    }
}

// Distribute a PHY state interval [start, start+dur) over the windows.
void
OnApState(Time start, Time duration, WifiPhyState state)
{
    if (state == WifiPhyState::IDLE || state == WifiPhyState::SLEEP || state == WifiPhyState::OFF)
    {
        return;
    }
    double a = start.GetSeconds();
    double b = a + duration.GetSeconds();
    for (int k = 0; k < g_nWin; ++k)
    {
        double w0 = g_warm + k;
        double w1 = w0 + 1.0;
        double ov = std::min(b, w1) - std::max(a, w0);
        if (ov > 0)
        {
            g_w[k].busy += ov;
        }
    }
}

void
OnApSniffRx(Ptr<const Packet> p,
            uint16_t,
            WifiTxVector,
            MpduInfo aMpdu,
            SignalNoiseDbm sn,
            uint16_t)
{
    int k = WinIdx(Simulator::Now().GetSeconds());
    if (k < 0)
    {
        return;
    }
    Ptr<Packet> c = p->Copy();
    if (aMpdu.type != NORMAL_MPDU)
    {
        AmpduSubframeHeader sub;
        c->RemoveHeader(sub);  // A-MPDU subframes carry a delimiter before the MAC header
    }
    WifiMacHeader hdr;
    if (c->PeekHeader(hdr) == 0 || !hdr.IsData())
    {
        return;  // count only data frames sent by stations
    }
    Mac48Address src = hdr.GetAddr2();
    auto& s = g_w[k].sig[src];
    s.first += sn.signal;
    s.second++;
    auto& r = g_w[k].snr[src];
    r.first += sn.signal - sn.noise;
    r.second++;
}

double
MeanOfStaMeans(const std::map<Mac48Address, std::pair<double, uint64_t>>& m)
{
    if (m.empty())
    {
        return std::nan("");
    }
    double acc = 0;
    for (const auto& kv : m)
    {
        acc += kv.second.first / kv.second.second;
    }
    return acc / m.size();
}
} // namespace

int
main(int argc, char* argv[])
{
    std::string standard = "ax";  // n | ac | ax
    uint32_t nSta = 10;
    double load = 0.5;            // fraction of the PHY data rate (aggregate)
    uint32_t seed = 1;            // 1..5
    double simTime = 15.0;
    double apX = 10.0, apY = 10.0;  // AP position (m); set to the value in the original study
    double area = 20.0;
    double rxSens = -88.0;        // dBm (manuscript)
    double noiseFig = 7.0;        // dB
    double refLoss = 46.6777;     // dB at 1 m (ns-3 default)
    uint32_t pktSize = 1472;      // UDP payload -> 1500-byte IP packet
    std::string out = "run.csv";
    bool header = false;

    CommandLine cmd(__FILE__);
    cmd.AddValue("standard", "n, ac or ax", standard);
    cmd.AddValue("nSta", "number of stations", nSta);
    cmd.AddValue("load", "aggregate offered load as a fraction of the PHY rate", load);
    cmd.AddValue("seed", "run number (seed) 1..5", seed);
    cmd.AddValue("simTime", "simulation time (s)", simTime);
    cmd.AddValue("warmup", "warm-up discarded (s)", g_warm);
    cmd.AddValue("apX", "AP x position (m)", apX);
    cmd.AddValue("apY", "AP y position (m)", apY);
    cmd.AddValue("area", "side of the square area (m)", area);
    cmd.AddValue("rxSensitivity", "receiver sensitivity (dBm)", rxSens);
    cmd.AddValue("noiseFigure", "receiver noise figure (dB)", noiseFig);
    cmd.AddValue("refLoss", "reference path loss at 1 m (dB)", refLoss);
    cmd.AddValue("out", "output CSV file (appended)", out);
    cmd.AddValue("header", "write the CSV header first", header);
    cmd.Parse(argc, argv);

    g_nWin = static_cast<int>(simTime - g_warm);
    g_w.assign(g_nWin, Window{});

    // Independent random streams for every run: the global seed is the seed level (1..5) and the
    // run number is a unique configuration index. With one run number per seed level only, all
    // loads and standards with the same N would share one station placement.
    uint64_t stdIdx = (standard == "n") ? 0 : (standard == "ac") ? 1 : 2;
    uint64_t cfgIdx = 1 + stdIdx * 10000 + nSta * 101 + static_cast<uint64_t>(load * 100 + 0.5);
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(cfgIdx);

    WifiStandard std;
    std::string mode, chan;
    double phyRateMbps;
    if (standard == "n")
    {
        std = WIFI_STANDARD_80211n;
        mode = "HtMcs7";
        chan = "{6, 20, BAND_2_4GHZ, 0}";
        phyRateMbps = 65.0;
    }
    else if (standard == "ac")
    {
        std = WIFI_STANDARD_80211ac;
        mode = "VhtMcs9";
        chan = "{42, 80, BAND_5GHZ, 0}";
        phyRateMbps = 390.0;
    }
    else if (standard == "ax")
    {
        std = WIFI_STANDARD_80211ax;
        mode = "HeMcs11";
        chan = "{42, 80, BAND_5GHZ, 0}";
        phyRateMbps = 600.0;  // HeMcs11, 80 MHz, 1 SS, 0.8 us GI (manuscript value)
    }
    else
    {
        NS_FATAL_ERROR("standard must be n, ac or ax");
    }

    NodeContainer apNode;
    apNode.Create(1);
    NodeContainer staNodes;
    staNodes.Create(nSta);

    YansWifiChannelHelper channel;
    channel.SetPropagationDelay("ns3::ConstantSpeedPropagationDelayModel");
    channel.AddPropagationLoss("ns3::LogDistancePropagationLossModel",
                               "Exponent", DoubleValue(3.0),
                               "ReferenceDistance", DoubleValue(1.0),
                               "ReferenceLoss", DoubleValue(refLoss));
    YansWifiPhyHelper phy;
    Ptr<YansWifiChannel> chanObj = channel.Create();
    phy.SetChannel(chanObj);
    phy.Set("ChannelSettings", StringValue(chan));
    phy.Set("TxPowerStart", DoubleValue(20.0));
    phy.Set("TxPowerEnd", DoubleValue(20.0));
    phy.Set("RxSensitivity", DoubleValue(rxSens));
    phy.Set("RxNoiseFigure", DoubleValue(noiseFig));
    phy.Set("Antennas", UintegerValue(1));
    phy.Set("MaxSupportedTxSpatialStreams", UintegerValue(1));
    phy.Set("MaxSupportedRxSpatialStreams", UintegerValue(1));

    WifiHelper wifi;
    wifi.SetStandard(std);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager",
                                 "DataMode", StringValue(mode),
                                 "ControlMode", StringValue(mode));
    if (std == WIFI_STANDARD_80211ax)
    {
        wifi.ConfigHeOptions("GuardInterval", TimeValue(NanoSeconds(800)));
    }
    else
    {
        wifi.ConfigHtOptions("ShortGuardIntervalSupported", BooleanValue(false));
    }

    WifiMacHelper mac;
    Ssid ssid("mac-kpi");
    mac.SetType("ns3::StaWifiMac", "Ssid", SsidValue(ssid));
    NetDeviceContainer staDev = wifi.Install(phy, mac, staNodes);
    mac.SetType("ns3::ApWifiMac",
                "Ssid", SsidValue(ssid),
                "BeaconInterval", TimeValue(MicroSeconds(102400)));  // 100 TU
    NetDeviceContainer apDev = wifi.Install(phy, mac, apNode);

    MobilityHelper mob;
    Ptr<ListPositionAllocator> apPos = CreateObject<ListPositionAllocator>();
    apPos->Add(Vector(apX, apY, 0.0));
    mob.SetPositionAllocator(apPos);
    mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mob.Install(apNode);
    std::ostringstream u;
    u << "ns3::UniformRandomVariable[Min=0.0|Max=" << area << "]";
    mob.SetPositionAllocator("ns3::RandomRectanglePositionAllocator",
                             "X", StringValue(u.str()), "Y", StringValue(u.str()));
    mob.Install(staNodes);

    // Link-budget RSSI at the AP, averaged over ALL stations. The rssi_dbm column can only average
    // stations whose frames the AP decoded, so it never shows a station below the sensitivity.
    PointerValue lossPtr;
    chanObj->GetAttribute("PropagationLossModel", lossPtr);
    Ptr<PropagationLossModel> loss = lossPtr.Get<PropagationLossModel>();
    double linkRssi = 0;
    uint32_t nBelow = 0;
    for (uint32_t i = 0; i < nSta; ++i)
    {
        double rx = loss->CalcRxPower(20.0,
                                      staNodes.Get(i)->GetObject<MobilityModel>(),
                                      apNode.Get(0)->GetObject<MobilityModel>());
        linkRssi += rx / nSta;
        nBelow += (rx < rxSens) ? 1 : 0;
    }

    InternetStackHelper stack;
    stack.Install(apNode);
    stack.Install(staNodes);
    Ipv4AddressHelper addr;
    addr.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer apIf = addr.Assign(apDev);
    addr.Assign(staDev);

    // Uplink UDP CBR: each STA offers load * PHY rate / N.
    uint16_t port = 9;
    PacketSinkHelper sinkH("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), port));
    ApplicationContainer sink = sinkH.Install(apNode.Get(0));
    sink.Start(Seconds(0.0));
    sink.Stop(Seconds(simTime));
    double perStaBps = load * phyRateMbps * 1e6 / nSta;
    OnOffHelper onoff("ns3::UdpSocketFactory", InetSocketAddress(apIf.GetAddress(0), port));
    onoff.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
    onoff.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
    onoff.SetAttribute("PacketSize", UintegerValue(pktSize));
    onoff.SetAttribute("DataRate", DataRateValue(DataRate(static_cast<uint64_t>(perStaBps))));
    ApplicationContainer apps = onoff.Install(staNodes);
    Ptr<UniformRandomVariable> jit = CreateObject<UniformRandomVariable>();
    for (uint32_t i = 0; i < apps.GetN(); ++i)
    {
        apps.Get(i)->SetStartTime(Seconds(jit->GetValue(0.0, 0.1)));  // de-synchronise starts
        apps.Get(i)->SetStopTime(Seconds(simTime));
        apps.Get(i)->TraceConnectWithoutContext("Tx", MakeCallback(&OnAppTx));
    }
    sink.Get(0)->TraceConnectWithoutContext("Rx", MakeCallback(&OnSinkRx));

    // Traces
    uint32_t apId = apNode.Get(0)->GetId();
    Config::ConnectWithoutContext(
        "/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/RemoteStationManager/MacTxDataFailed",
        MakeCallback(&OnMacTxDataFailed));
    std::ostringstream apPhy;
    apPhy << "/NodeList/" << apId << "/DeviceList/0/$ns3::WifiNetDevice/Phy/";
    Config::ConnectWithoutContext(apPhy.str() + "State/RxError", MakeCallback(&OnApRxError));
    Config::ConnectWithoutContext(apPhy.str() + "State/State", MakeCallback(&OnApState));
    Config::ConnectWithoutContext(apPhy.str() + "MonitorSnifferRx", MakeCallback(&OnApSniffRx));
    for (uint32_t i = 0; i < staNodes.GetN(); ++i)
    {
        std::ostringstream p;
        p << "/NodeList/" << staNodes.Get(i)->GetId()
          << "/DeviceList/0/$ns3::WifiNetDevice/Mac/BE_Txop/CwTrace";
        Config::ConnectWithoutContext(p.str(), MakeCallback(&OnCw));
        std::ostringstream q;
        q << "/NodeList/" << staNodes.Get(i)->GetId() << "/DeviceList/0/$ns3::WifiNetDevice/Mac/";
        Config::ConnectWithoutContext(q.str() + "MpduResponseTimeout", MakeCallback(&OnMpduTimeout));
        Config::ConnectWithoutContext(q.str() + "PsduResponseTimeout", MakeCallback(&OnPsduTimeout));
    }

    Simulator::Stop(Seconds(simTime));
    Simulator::Run();
    Simulator::Destroy();

    std::ofstream f(out, std::ios::app);
    if (header)
    {
        f << "standard,n_sta,load,seed,config_id,run_id,window,t_start,phy_rate_mbps,"
             "thr_mbps,thr_frac,tx_pkts,rx_pkts,loss_rate,retx_per_sta,mpdu_fail_per_sta,coll_per_sta,"
             "cu_pct,cw_mean,rssi_dbm,snr_db,beacon_ms,n_sta_heard,rssi_link_dbm,n_sta_below_sens\n";
    }
    std::ostringstream cfg;
    cfg << standard << "_N" << nSta << "_L" << static_cast<int>(load * 100 + 0.5);
    for (int k = 0; k < g_nWin; ++k)
    {
        const Window& w = g_w[k];
        double thr = w.rxBytes * 8.0 / 1e6;
        double loss = w.txPkts ? std::max(0.0, 1.0 - double(w.rxPkts) / w.txPkts) : std::nan("");
        f << standard << ',' << nSta << ',' << load << ',' << seed << ',' << cfg.str() << ','
          << cfg.str() << "_S" << seed << ',' << k << ',' << g_warm + k << ',' << phyRateMbps
          << ',' << thr << ',' << thr / phyRateMbps << ',' << w.txPkts << ',' << w.rxPkts << ','
          << loss << ',' << double(w.txFail) / nSta << ',' << double(w.macFail) / nSta << ','
          << double(w.rxErr) / nSta << ','
          << 100.0 * std::min(1.0, w.busy) << ',' << (w.cwN ? w.cwSum / w.cwN : std::nan(""))
          << ',' << MeanOfStaMeans(w.sig) << ',' << MeanOfStaMeans(w.snr) << ',' << 102.4 << ',' << w.sig.size() << ',' << linkRssi << ',' << nBelow
          << '\n';
    }
    return 0;
}
