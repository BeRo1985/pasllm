(******************************************************************************
 *                                    PasLLM                                  *
 ******************************************************************************
 *                         Version see PasLLM.Version.inc                     *
 ******************************************************************************
 *                                   License                                  *
 *============================================================================*
 *                                                                            *
 * It is dual-licensed under the terms of the AGPL 3.0 license and            *
 * a commercial license for proprietary use. See the license.txt file in the  *
 * project root for details.                                                  *
 *                                                                            *
 ******************************************************************************
 *                               AGPL 3.0 license                             *
 *============================================================================*
 *                                                                            *
 * PasLLM - A LLM interference engine                                         *
 * Copyright (C) 2025-2025, Benjamin Rosseaux (benjamin@rosseaux.com)         *
 *                                                                            *
 *  This program is free software: you can redistribute it and/or modify      *
 *  it under the terms of the GNU Affero General Public License as published  *
 *  by the Free Software Foundation, either version 3 of the License, or      *
 *  (at your option) any later version.                                       *
 *                                                                            *
 *  This program is distributed in the hope that it will be useful,           *
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of            *
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the             *
 *  GNU Affero General Public License for more details.                       *
 *                                                                            *
 *  You should have received a copy of the GNU Affero General Public License  *
 *  along with this program.  If not, see <https://www.gnu.org/licenses/>.    *
 *                                                                            *
 ******************************************************************************
 *                              Commercial license                            *
 *============================================================================*
 *                                                                            *
 * Contact the author (benjamin@rosseaux.com) for details, as it is custom    *
 * for every use case.                                                        *
 *                                                                            *
 ******************************************************************************
 *                  General guidelines for code contributors                  *
 *============================================================================*
 *                                                                            *
 * 1. Make sure you are legally allowed to make a contribution under the same *
 *    license(s).                                                             *
 * 2. The license headers goes at the top of each source file, with           *
 *    appropriate copyright notice.                                           *
 * 3. After a pull request, check the status of your pull request on          *
      http://github.com/BeRo1985/PasLLM                                       *
 * 4. Write code, which is compatible with Delphi >=11.2 and FreePascal       *
 *    >= 3.3.1                                                                *
 * 5. Don't use Delphi-only, FreePascal-only or Lazarus-only libraries/units, *
 *    but if needed, make it out-ifdef-able.                                  *
 * 6. No use of third-party libraries/units as possible, but if needed, make  *
 *    it out-ifdef-able.                                                      *
 * 7. Try to use const when possible.                                         *
 * 8. Make sure to comment out writeln, used while debugging.                 *
 * 9. Make sure the code compiles on 32-bit and 64-bit platforms (x86-32,     *
 *    x86-64, ARM, ARM64, etc.).                                              *
 * 10. Make sure the code runs on platforms with weak and strong memory       *
 *     models without any issues.                                             *
 *                                                                            *
 ******************************************************************************)
unit PasLLM.Audio.MPEG.Multichannel;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// The multichannel extension of MPEG audio (13818-3, 2.5) for all three layers.
//
// Layer I and II: an MPEG-1 decoder reads the frames as stereo, Lo and Ro, a downmix of all channels; behind their
// audio data, where it sees ancillary data, come up to three further transmission channels, a low frequency channel
// and up to seven multilingual channels, and what does not fit goes on in a frame of the extension stream. The further
// channels are coded as Layer II codes, may take their samples from another channel (dynamic crosstalk) or be
// predicted from Lo and Ro; the channels of the presentation that were not transmitted are then won back from the
// downmix (dematrixing), and all of them de-normalized. Everything happens on subband samples: what comes out are the
// subband slots of every channel of the presentation, for the same polyphase synthesis as stereo, of the multilingual
// channels at their own sampling frequency, and 12 samples a frame of the low frequency channel at 1/96 of the
// sampling frequency. The caller hands over the bits of the extension in one piece, from its header on; reading
// them, the extension stream and the three frames that make one of Layer I are its business.
//
// Layer III (13818-3, 2.5.1.16, 2.5.1.19 to 2.5.1.23 and 2.5.3.3): the extension sits in the main data of a frame
// behind the audio data of Lo and Ro: a header, its CRC, the composite status - which says for every channel and
// group of scalefactor bands where its spectrum comes from: its own transmitted channel (TC), another one scaled
// down, or Lo and Ro by dematrixing - and the side information of the transmitted channels, of the low frequency
// channel and of the multilingual channels. Their main data has a bit reservoir of its own, which mc_data_begin
// reaches back into, made of nothing but that main data of the frames before. A transmitted channel codes only the
// scalefactor bands some channel takes from it, one after the other. The channels are put together in the domain of
// the spectra, before the hybrid filterbank, out of which they come as subband slots like those of Lo and Ro. The low
// frequency channel has six lines a granule, through the inverse MDCT of a short block, which gives its six samples
// at 1/96 of the sampling frequency.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.MPEG.Tables,
     PasLLM.Audio.MPEG.Common,
     PasLLM.Audio.MPEG.Layer12,
     PasLLM.Audio.MPEG.Layer3;

const PasLLMAudioMPEGMultichannelOutputs=7;

      PasLLMAudioMPEGMultilingualChannels=7;

      // Samples a frame of the low frequency channel
      PasLLMAudioMPEGLFESamples=12;

      // The most transmission channels of the extension of Layer I and II
      PasLLMAudioMPEGMultichannelExtensionChannels=3;

      // How much of the main data of the extension of Layer III is kept for the frames after: more than mc_data_begin
      // reaches
      PasLLMAudioMPEGMultichannel3ReservoirBytes=4096;

type // The channels of the presentation; a mono surround is LeftSurround, the second stereo programme Left2 and Right2
     TPasLLMAudioMPEGMultichannelOutput=
      (
       Left,
       Right,
       Center,
       LeftSurround,
       RightSurround,
       Left2,
       Right2
      );

     // Front and surround channels: 3/2, 3/1, 3/0, 2/2, 2/1, 2/0 and 1/0, each perhaps with a second stereo programme
     TPasLLMAudioMPEGMultichannelConfiguration=
      (
       ThreeTwo,
       ThreeOne,
       ThreeZero,
       TwoTwo,
       TwoOne,
       TwoZero,
       OneZero
      );

     { TPasLLMAudioMPEGMultichannelHeader }

     // The header of the extension (13818-3, 2.5.2.13), and what follows from it with the header of the frame
     TPasLLMAudioMPEGMultichannelHeader=record
      public
       ExtensionStream:boolean;
       // Bytes of ancillary data of MPEG-1 at the end of the frame, where they are given
       AncillaryBytes:TPasLLMInt32;
       // 0 none, 1 a center, 3 a center limited to subbands below 12 (phantom coding)
       Center:TPasLLMInt32;
       // 0 none, 1 mono, 2 stereo, 3 a second stereo programme instead
       Surround:TPasLLMInt32;
       LFE:boolean;
       AudioMix:boolean;
       DematrixProcedure:TPasLLMInt32;
       MultilingualChannels:TPasLLMInt32;
       MultilingualHalfRate:boolean;
       MultilingualLayer3:boolean;
       CopyrightBit:boolean;
       CopyrightStart:boolean;
       Configuration:TPasLLMAudioMPEGMultichannelConfiguration;
       SecondStereo:boolean;
       // How many transmission channels the extension has (nmch), and how many of them are not the second stereo
       // programme
       ExtensionChannels:TPasLLMInt32;
       MainExtensionChannels:TPasLLMInt32;
       // The bits of the header
       Bits:TPasLLMInt32;
       // Read behind the audio data of a frame with aBase. Layer III gives the ancillary bytes always
       procedure Read(var aReader:TPasLLMAudioMPEGBitReader;const aBase:TPasLLMAudioMPEGHeader);
       function Present(const aOutput:TPasLLMAudioMPEGMultichannelOutput):boolean;
     end;
     PPasLLMAudioMPEGMultichannelHeader=^TPasLLMAudioMPEGMultichannelHeader;

     TPasLLMAudioMPEGMultichannelSlots=array[TPasLLMAudioMPEGMultichannelOutput] of TPasLLMAudioMPEGSubbandSlots;

     TPasLLMAudioMPEGMultilingualSlots=array[0..PasLLMAudioMPEGMultilingualChannels-1] of TPasLLMAudioMPEGSubbandSlots;

     TPasLLMAudioMPEGLFESamples=array[0..PasLLMAudioMPEGLFESamples-1] of TPasLLMDouble;
     PPasLLMAudioMPEGLFESamples=^TPasLLMAudioMPEGLFESamples;

     { TPasLLMAudioMPEGMultichannelDecoder }

     // What the extension of a frame gives, in whichever layer: the subband slots of the channels of its presentation
     // and of its multilingual channels, and the samples of its low frequency channel
     TPasLLMAudioMPEGMultichannelDecoder=class
      protected
       fHeader:TPasLLMAudioMPEGMultichannelHeader;
       fSoundHeader:TPasLLMAudioMPEGMultichannelHeader;
       fOutputs:TPasLLMAudioMPEGMultichannelSlots;
       fMultilingual:TPasLLMAudioMPEGMultilingualSlots;
       fMultilingualSlots:TPasLLMInt32;
       fLFE:TPasLLMAudioMPEGLFESamples;
       function GetOutput(const aOutput:TPasLLMAudioMPEGMultichannelOutput):PPasLLMAudioMPEGSubbandSlots;
       function GetMultilingual(const aChannel:TPasLLMInt32):PPasLLMAudioMPEGSubbandSlots;
       function GetLFE:PPasLLMAudioMPEGLFESamples;
      public
       constructor Create; reintroduce; virtual;
       destructor Destroy; override;
       // Forgets the frames before: after a jump
       procedure Reset; virtual;
       // Every channel silent, for a frame whose extension is not sound
       procedure Silence; virtual;
      public
       // The header of the last extension that was sound
       property Header:TPasLLMAudioMPEGMultichannelHeader read fSoundHeader;
       property Outputs[const aOutput:TPasLLMAudioMPEGMultichannelOutput]:PPasLLMAudioMPEGSubbandSlots read GetOutput;
       property Multilingual[const aChannel:TPasLLMInt32]:PPasLLMAudioMPEGSubbandSlots read GetMultilingual;
       // 36 slots, or 18 at half the sampling frequency
       property MultilingualSlots:TPasLLMInt32 read fMultilingualSlots;
       property LFE:PPasLLMAudioMPEGLFESamples read GetLFE;
     end;

     { TPasLLMAudioMPEGMultichannelLayer12 }

     // The extension of the frames of one stream in Layer I and II: its prediction reaches back into the frame before
     TPasLLMAudioMPEGMultichannelLayer12=class(TPasLLMAudioMPEGMultichannelDecoder)
      private
       // The last nine slots of Lo and Ro in the subbands of prediction
       fHistory:array[0..1,0..8,0..7] of TPasLLMDouble;
       // The transmission channels of the extension: allocation, scalefactors, samples before and after them
       fAllocation:array[0..PasLLMAudioMPEGMultichannelExtensionChannels-1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
       fScalefactors:array[0..PasLLMAudioMPEGMultichannelExtensionChannels-1,0..PasLLMAudioMPEGSubbands-1,0..2] of TPasLLMDouble;
       fNormalized:array[0..PasLLMAudioMPEGMultichannelExtensionChannels-1] of TPasLLMAudioMPEGSubbandSlots;
       fScaled:array[0..PasLLMAudioMPEGMultichannelExtensionChannels-1] of TPasLLMAudioMPEGSubbandSlots;
      public
       constructor Create; override;
       destructor Destroy; override;
       procedure Reset; override;
       // The extension behind aReader, which holds its bits in one piece from its header on, with what the frame aBase
       // left: Lo and Ro after and before their scalefactors, and their allocation (Layer I: any of its three frames).
       // False where the extension is not there or its CRC is wrong; else the slots of every channel, silent where a
       // channel is not present
       function Decode(const aBase:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                       const aLo,aRo,aNormalizedLo,aNormalizedRo:PPasLLMAudioMPEGSubbandSlots;
                       const aAllocation:PPasLLMAudioMPEGLayer12Allocation):boolean;
     end;

     { TPasLLMAudioMPEGMultichannelLayer3 }

     // The extension of the frames of one stream in Layer III, with the reservoir of its main data and the overlap of
     // the hybrid filterbanks of its channels
     TPasLLMAudioMPEGMultichannelLayer3=class(TPasLLMAudioMPEGMultichannelDecoder)
      private
       fReservoir:array[0..PasLLMAudioMPEGMultichannel3ReservoirBytes-1] of TPasLLMUInt8;
       fReservoirBytes:TPasLLMInt32;
       fMainData:array[0..(PasLLMAudioMPEGMultichannel3ReservoirBytes*4)-1] of TPasLLMUInt8;
       fScalefactors:array[2..6] of TPasLLMAudioMPEGLayer3Scalefactors;
       fMultilingualScalefactors:array[0..PasLLMAudioMPEGMultilingualChannels-1] of TPasLLMAudioMPEGLayer3Scalefactors;
       fOverlap:array[TPasLLMAudioMPEGMultichannelOutput] of TPasLLMAudioMPEGLayer3Overlap;
       fMultilingualOverlap:array[0..PasLLMAudioMPEGMultilingualChannels-1] of TPasLLMAudioMPEGLayer3Overlap;
       fLFEOverlap:array[0..5] of TPasLLMDouble;
      public
       constructor Create; override;
       destructor Destroy; override;
       procedure Reset; override;
       // The extension of a frame with aBase, whose Lo and Ro aLayer3 has just decoded: aBits bits in aData from bit
       // aFirst on, which lies in its byte where the extension lies in the bytes of the main data, so that byte
       // alignment holds; it ends where the frame gives way to the main data of the next (less its ancillary bytes),
       // followed by the data of its frame in the extension stream. False where it is not there, its CRC is wrong or
       // its main data reaches back further than the reservoir
       function Decode(const aBase:TPasLLMAudioMPEGHeader;const aData:PPasLLMUInt8Array;const aFirst,aBits:TPasLLMSizeInt;
                       const aLayer3:TPasLLMAudioMPEGLayer3Decoder):boolean;
     end;

// The subband group of a subband (13818-3, 2.5.2.15)
function PasLLMAudioMPEGMultichannelSubbandGroup(const aSubband:TPasLLMInt32):TPasLLMInt32;

implementation

type TPasLLMAudioMPEGMultichannelRoles=array[TPasLLMAudioMPEGMultichannelConfiguration,0..7,0..2] of TPasLLMUInt8;

     TPasLLMAudioMPEGMultichannelConfigurationValues=array[TPasLLMAudioMPEGMultichannelConfiguration] of TPasLLMUInt8;

     TPasLLMAudioMPEGMultichannelCrosstalk4=array[0..15,0..2] of TPasLLMInt8;

     TPasLLMAudioMPEGMultichannelCrosstalk3=array[0..7,0..1] of TPasLLMInt8;

     TPasLLMAudioMPEGMultichannelCrosstalk1=array[0..1] of TPasLLMInt8;

     // The three scalefactors of one subband of one channel in Layer I and II
     TPasLLMAudioMPEGMultichannelThree=array[0..2] of TPasLLMDouble;
     PPasLLMAudioMPEGMultichannelThree=^TPasLLMAudioMPEGMultichannelThree;

     // Per granule, channel 2 to 6 and scalefactor band, or per granule, channel and group of scalefactor bands
     TPasLLMAudioMPEGMultichannelPresence=array[0..1,2..6,0..21] of boolean;

     TPasLLMAudioMPEGMultichannelGroupValues=array[0..1,2..6,0..14] of TPasLLMInt32;

     TPasLLMAudioMPEGMultichannelTransform6=array[0..5,0..5] of TPasLLMDouble;

     TPasLLMAudioMPEGMultichannelShortWindow=array[0..11] of TPasLLMDouble;

     TPasLLMAudioMPEGMultichannelPower43=array[0..8206] of TPasLLMDouble;

const RoleNone=7;

      OneOverSquareRoot2:TPasLLMDouble=0.70710678118654752440;

      SquareRoot2:TPasLLMDouble=1.41421356237309504880;

      // A quarter of the step of a power of two, for the attenuations of Layer III
      QuarterStep:TPasLLMDouble=0.25;

      // As a decimal: the quotient 4.0/3.0 of two constants Single holds exactly is folded in Single precision
      FourThirds:TPasLLMDouble=1.3333333333333333333;

      // Below this a determinant of the downmix counts as zero
      DeterminantEpsilon:TPasLLMDouble=1e-9;

      // The subbands of each of the 12 subband groups
      SubbandGroups:array[0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8=
       (0,1,2,3,4,5,6,7,8,8,9,9,10,10,10,10,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11);

      // The channels of the presentation in T2, T3 and T4 for each transmission channel allocation, as the ordinal of
      // their output; the second stereo programme comes after the others. Allocations that do not exist are taken as 0
      Roles:TPasLLMAudioMPEGMultichannelRoles=
       (
        // 3/2: C LS RS, L LS RS, R LS RS, C L RS, C LS R, C L R, R L RS, L LS R
        ((2,3,4),(0,3,4),(1,3,4),(2,0,4),(2,3,1),(2,0,1),(1,0,4),(0,3,1)),
        // 3/1: C S, L S, R S, C L, C R, L R
        ((2,3,7),(0,3,7),(1,3,7),(2,0,7),(2,1,7),(0,1,7),(2,3,7),(2,3,7)),
        // 3/0: C, L, R, and the second stereo programme
        ((2,5,6),(0,5,6),(1,5,6),(2,5,6),(2,5,6),(2,5,6),(2,5,6),(2,5,6)),
        // 2/2: LS RS, L RS, LS R, L R
        ((3,4,7),(0,4,7),(3,1,7),(0,1,7),(3,4,7),(3,4,7),(3,4,7),(3,4,7)),
        // 2/1: S, L, R
        ((3,7,7),(0,7,7),(1,7,7),(3,7,7),(3,7,7),(3,7,7),(3,7,7),(3,7,7)),
        // 2/0 and 1/0: only the second stereo programme
        ((5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7)),
        ((5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7),(5,6,7))
       );

      AllocationBits:TPasLLMAudioMPEGMultichannelConfigurationValues=(3,3,2,2,2,0,0);

      CrosstalkBits:TPasLLMAudioMPEGMultichannelConfigurationValues=(4,3,1,3,1,0,0);

      ExtensionChannelCounts:TPasLLMAudioMPEGMultichannelConfigurationValues=(3,2,1,2,1,0,0);

      // Dynamic crosstalk: where T2, T3 and T4 take their samples from. -1 transmitted, 0 from Lo or Ro as the channel
      // in it says, 2 to 4 from that transmission channel. Forbidden modes as none
      Crosstalk4:TPasLLMAudioMPEGMultichannelCrosstalk4=
       (
        (-1,-1,-1),(-1,-1,0),(-1,0,-1),(0,-1,-1),(-1,0,0),(0,-1,0),(0,0,-1),(0,0,0),
        (-1,-1,3),(-1,2,-1),(-1,-1,2),(-1,2,0),(-1,0,2),(0,-1,3),(-1,2,2),(-1,-1,-1)
       );
      Crosstalk3:TPasLLMAudioMPEGMultichannelCrosstalk3=
       (
        (-1,-1),(-1,0),(0,-1),(0,0),(-1,2),(-1,-1),(-1,-1),(-1,-1)
       );
      Crosstalk1:TPasLLMAudioMPEGMultichannelCrosstalk1=(-1,0);

      // The first scalefactor band of every scalefactor band group of Layer III, long blocks and short ones (13818-3,
      // 2.5.2.16), and how many groups there are
      LongGroupFirst:array[0..15] of TPasLLMUInt8=(0,3,6,9,10,11,12,13,14,15,16,17,18,19,20,22);
      ShortGroupFirst:array[0..12] of TPasLLMUInt8=(0,1,2,3,4,5,6,7,8,9,10,11,13);

      // The channels dematrix_select lets dematrixing win back, as bits of the channels 2 (L) to 6 (RS); 4 bits in
      // 3/2, 3/1 and 2/2, 3 bits in 3/0 and 2/1, where the third column is C or S
      DematrixSelect4:array[0..15] of TPasLLMUInt8=
       (
        0,1 shl 2,1 shl 3,(1 shl 2) or (1 shl 3),1 shl 4,(1 shl 2) or (1 shl 4),(1 shl 3) or (1 shl 4),1 shl 5,
        (1 shl 3) or (1 shl 5),(1 shl 4) or (1 shl 5),1 shl 6,(1 shl 2) or (1 shl 6),(1 shl 4) or (1 shl 6),
        (1 shl 5) or (1 shl 6),(1 shl 2) or (1 shl 5),0
       );
      DematrixSelect3:array[0..7] of TPasLLMUInt8=(0,1,3,4,5,6,0,0);

      // The prediction coefficients of Layer III
      PredictionCoefficients:array[0..7] of TPasLLMDouble=(-0.61199,-0.24565,0.24565,0.61199,1.15831,1.97304,3.18805,5.0);

      // Lines of a dematrixed phantom center, by the sampling frequency 44.1, 48 and 32 kHz
      PhantomLines:array[0..2] of TPasLLMInt32=(238,230,296);

var DCTIV6:TPasLLMAudioMPEGMultichannelTransform6;
    WindowShort:TPasLLMAudioMPEGMultichannelShortWindow;
    Power43:TPasLLMAudioMPEGMultichannelPower43;

function PasLLMAudioMPEGMultichannelSubbandGroup(const aSubband:TPasLLMInt32):TPasLLMInt32;
begin
 result:=SubbandGroups[aSubband];
end;

{ TPasLLMAudioMPEGMultichannelHeader }

procedure TPasLLMAudioMPEGMultichannelHeader.Read(var aReader:TPasLLMAudioMPEGBitReader;const aBase:TPasLLMAudioMPEGHeader);
var Start:TPasLLMSizeInt;
begin
 Start:=aReader.Position;

 // The fields
 ExtensionStream:=aReader.ReadBit;
 if ExtensionStream or (aBase.Layer=3) then begin
  AncillaryBytes:=aReader.Read(8);
 end else begin
  AncillaryBytes:=0;
 end;
 Center:=aReader.Read(2);
 Surround:=aReader.Read(2);
 LFE:=aReader.ReadBit;
 AudioMix:=aReader.ReadBit;
 DematrixProcedure:=aReader.Read(2);
 MultilingualChannels:=aReader.Read(3);
 MultilingualHalfRate:=aReader.ReadBit;
 MultilingualLayer3:=aReader.ReadBit;
 CopyrightBit:=aReader.ReadBit;
 CopyrightStart:=aReader.ReadBit;
 Bits:=aReader.Position-Start;

 // The configuration: a mono frame is 1/0, else the center makes it three front channels
 SecondStereo:=Surround=3;
 if aBase.Mode=TPasLLMAudioMPEGChannelMode.Mono then begin
  Configuration:=TPasLLMAudioMPEGMultichannelConfiguration.OneZero;
 end else if Center<>0 then begin
  case Surround of
   1:begin
    Configuration:=TPasLLMAudioMPEGMultichannelConfiguration.ThreeOne;
   end;
   2:begin
    Configuration:=TPasLLMAudioMPEGMultichannelConfiguration.ThreeTwo;
   end;
   else begin
    Configuration:=TPasLLMAudioMPEGMultichannelConfiguration.ThreeZero;
   end;
  end;
 end else begin
  case Surround of
   1:begin
    Configuration:=TPasLLMAudioMPEGMultichannelConfiguration.TwoOne;
   end;
   2:begin
    Configuration:=TPasLLMAudioMPEGMultichannelConfiguration.TwoTwo;
   end;
   else begin
    Configuration:=TPasLLMAudioMPEGMultichannelConfiguration.TwoZero;
   end;
  end;
 end;
 MainExtensionChannels:=ExtensionChannelCounts[Configuration];
 ExtensionChannels:=MainExtensionChannels;
 if SecondStereo then begin
  inc(ExtensionChannels,2);
 end;
end;

function TPasLLMAudioMPEGMultichannelHeader.Present(const aOutput:TPasLLMAudioMPEGMultichannelOutput):boolean;
begin
 case aOutput of
  TPasLLMAudioMPEGMultichannelOutput.Left:begin
   result:=true;
  end;
  TPasLLMAudioMPEGMultichannelOutput.Right:begin
   result:=Configuration<>TPasLLMAudioMPEGMultichannelConfiguration.OneZero;
  end;
  TPasLLMAudioMPEGMultichannelOutput.Center:begin
   result:=Configuration in [TPasLLMAudioMPEGMultichannelConfiguration.ThreeTwo,
                             TPasLLMAudioMPEGMultichannelConfiguration.ThreeOne,
                             TPasLLMAudioMPEGMultichannelConfiguration.ThreeZero];
  end;
  TPasLLMAudioMPEGMultichannelOutput.LeftSurround:begin
   result:=Configuration in [TPasLLMAudioMPEGMultichannelConfiguration.ThreeTwo,
                             TPasLLMAudioMPEGMultichannelConfiguration.ThreeOne,
                             TPasLLMAudioMPEGMultichannelConfiguration.TwoTwo,
                             TPasLLMAudioMPEGMultichannelConfiguration.TwoOne];
  end;
  TPasLLMAudioMPEGMultichannelOutput.RightSurround:begin
   result:=Configuration in [TPasLLMAudioMPEGMultichannelConfiguration.ThreeTwo,
                             TPasLLMAudioMPEGMultichannelConfiguration.TwoTwo];
  end;
  else begin
   result:=SecondStereo;
  end;
 end;
end;

{ TPasLLMAudioMPEGMultichannelDecoder }

constructor TPasLLMAudioMPEGMultichannelDecoder.Create;
begin
 inherited Create;
 FillChar(fHeader,SizeOf(fHeader),#0);
 FillChar(fSoundHeader,SizeOf(fSoundHeader),#0);
 Silence;
end;

destructor TPasLLMAudioMPEGMultichannelDecoder.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMAudioMPEGMultichannelDecoder.Reset;
begin
 FillChar(fHeader,SizeOf(fHeader),#0);
 FillChar(fSoundHeader,SizeOf(fSoundHeader),#0);
 Silence;
end;

procedure TPasLLMAudioMPEGMultichannelDecoder.Silence;
begin
 FillChar(fOutputs,SizeOf(fOutputs),#0);
 FillChar(fMultilingual,SizeOf(fMultilingual),#0);
 FillChar(fLFE,SizeOf(fLFE),#0);
 if fSoundHeader.MultilingualHalfRate then begin
  fMultilingualSlots:=18;
 end else begin
  fMultilingualSlots:=36;
 end;
end;

function TPasLLMAudioMPEGMultichannelDecoder.GetOutput(const aOutput:TPasLLMAudioMPEGMultichannelOutput):PPasLLMAudioMPEGSubbandSlots;
begin
 result:=@fOutputs[aOutput];
end;

function TPasLLMAudioMPEGMultichannelDecoder.GetMultilingual(const aChannel:TPasLLMInt32):PPasLLMAudioMPEGSubbandSlots;
begin
 result:=@fMultilingual[aChannel];
end;

function TPasLLMAudioMPEGMultichannelDecoder.GetLFE:PPasLLMAudioMPEGLFESamples;
begin
 result:=@fLFE;
end;

{ TPasLLMAudioMPEGMultichannelLayer12 }

constructor TPasLLMAudioMPEGMultichannelLayer12.Create;
begin
 inherited Create;
 FillChar(fHistory,SizeOf(fHistory),#0);
end;

destructor TPasLLMAudioMPEGMultichannelLayer12.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMAudioMPEGMultichannelLayer12.Reset;
begin
 inherited Reset;
 FillChar(fHistory,SizeOf(fHistory),#0);
end;

function TPasLLMAudioMPEGMultichannelLayer12.Decode(const aBase:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                                    const aLo,aRo,aNormalizedLo,aNormalizedRo:PPasLLMAudioMPEGSubbandSlots;
                                                    const aAllocation:PPasLLMAudioMPEGLayer12Allocation):boolean;
var Table,MultilingualTable:TPasLLMAudioMPEGLayer12Table;
    Start,CRCEnd:TPasLLMSizeInt;
    CRC,TransmittedCRC:TPasLLMUInt32;
    Channels,Channel,Subband,Group,Slot,Granule,Part,Index,Source,Predictor,Coefficient,Delay,Levels,Bits,Granules,
    Unknowns,Known:TPasLLMInt32;
    TCAllocation,CrosstalkMode:array[0..11] of TPasLLMInt32;
    SecondStereoCrosstalk:array[0..11] of boolean;
    CrosstalkLR,CrosstalkOn,PredictionOn,AllGroups,Grouped:boolean;
    // Where each transmission channel of the extension takes its samples from in each subband group: -1 its own, else
    // the transmission channel (0 Lo, 1 Ro, 2.. the extension)
    Sources:array[0..PasLLMAudioMPEGMultichannelExtensionChannels-1,0..11] of TPasLLMInt32;
    // Prediction: whether a subband group has it, and for each transmission channel and its two sources the
    // coefficients and the delay
    PredictionGroups:array[0..7] of boolean;
    PredictorCounts:array[0..7] of TPasLLMInt32;
    PredictorSelect:array[0..7,0..5] of TPasLLMInt32;
    PredictorChannels:array[0..7,0..5] of TPasLLMInt32;
    PredictorDelays:array[0..7,0..5] of TPasLLMInt32;
    PredictorCoefficients:array[0..7,0..5,0..2] of TPasLLMDouble;
    SCFSI:array[0..PasLLMAudioMPEGMultichannelExtensionChannels-1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
    LFEAllocation:TPasLLMInt32;
    LFEScalefactor:TPasLLMDouble;
    MultilingualAllocation:array[0..PasLLMAudioMPEGMultilingualChannels-1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
    MultilingualSCFSI:array[0..PasLLMAudioMPEGMultilingualChannels-1,0..PasLLMAudioMPEGSubbands-1] of TPasLLMUInt8;
    MultilingualScalefactors:array[0..PasLLMAudioMPEGMultilingualChannels-1,0..PasLLMAudioMPEGSubbands-1,0..2] of TPasLLMDouble;
    Values:TPasLLMAudioMPEGMultichannelThree;
    Weights:array[0..1,TPasLLMAudioMPEGMultichannelOutput] of TPasLLMDouble;
    Denormalization:array[TPasLLMAudioMPEGMultichannelOutput] of TPasLLMDouble;
    Role,UnknownRoles:array[0..2] of TPasLLMInt32;
    Output:TPasLLMAudioMPEGMultichannelOutput;
    Sum,LeftSide,RightSide,LeftWeight0,LeftWeight1,RightWeight0,RightWeight1,Determinant,Solution0,Solution1:TPasLLMDouble;
    IsKnown:array[TPasLLMAudioMPEGMultichannelOutput] of boolean;

 // Reads the scalefactors of one subband of one channel after its scfsi
 procedure ReadScalefactors(const aSCFSI:TPasLLMInt32;const aScalefactors:PPasLLMDouble);
 var First,Second:TPasLLMInt32;
 begin
  case aSCFSI of
   0:begin
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[0]:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[1]:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[2]:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
   end;
   1:begin
    First:=aReader.Read(6);
    Second:=aReader.Read(6);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[0]:=PasLLMAudioMPEGLayer12Scalefactor(First);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[1]:=PasLLMAudioMPEGLayer12Scalefactor(First);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[2]:=PasLLMAudioMPEGLayer12Scalefactor(Second);
   end;
   2:begin
    First:=aReader.Read(6);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[0]:=PasLLMAudioMPEGLayer12Scalefactor(First);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[1]:=PasLLMAudioMPEGLayer12Scalefactor(First);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[2]:=PasLLMAudioMPEGLayer12Scalefactor(First);
   end;
   else begin
    First:=aReader.Read(6);
    Second:=aReader.Read(6);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[0]:=PasLLMAudioMPEGLayer12Scalefactor(First);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[1]:=PasLLMAudioMPEGLayer12Scalefactor(Second);
    PPasLLMAudioMPEGMultichannelThree(aScalefactors)^[2]:=PasLLMAudioMPEGLayer12Scalefactor(Second);
   end;
  end;
 end;

 // The samples of transmission channel aChannel (0 Lo, 1 Ro, 2.. the extension) before their scalefactors
 function NormalizedOf(const aChannel:TPasLLMInt32):PPasLLMAudioMPEGSubbandSlots;
 begin
  case aChannel of
   0:begin
    result:=aNormalizedLo;
   end;
   1:begin
    result:=aNormalizedRo;
   end;
   else begin
    result:=@fNormalized[aChannel-2];
   end;
  end;
 end;

 // Lo or Ro after their scalefactors, aSlot slots into the frame, from the frame before where it is negative
 function Compatible(const aChannel,aSlot,aSubband:TPasLLMInt32):TPasLLMDouble;
 begin
  if aSlot>=0 then begin
   if aChannel=0 then begin
    result:=aLo^[aSlot,aSubband];
   end else begin
    result:=aRo^[aSlot,aSubband];
   end;
  end else begin
   result:=fHistory[aChannel,9+aSlot,aSubband];
  end;
 end;

begin
 result:=false;
 Start:=aReader.Position;

 // The header and its CRC
 fHeader.Read(aReader,aBase);
 TransmittedCRC:=aReader.Read(16);
 CRCEnd:=aReader.Position;
 Channels:=fHeader.ExtensionChannels;

 // The table: that of 48 kHz below 27 subbands, else that of 44.1 and 32 kHz, at every bit rate
 if aBase.SampleRateIndex=1 then begin
  Table.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG1,27);
 end else begin
  Table.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG1,30);
 end;

 // The composite status: transmission channel allocation, dynamic crosstalk, prediction
 FillChar(TCAllocation,SizeOf(TCAllocation),#0);
 FillChar(CrosstalkMode,SizeOf(CrosstalkMode),#0);
 FillChar(SecondStereoCrosstalk,SizeOf(SecondStereoCrosstalk),#0);
 FillChar(PredictionGroups,SizeOf(PredictionGroups),#0);
 FillChar(PredictorSelect,SizeOf(PredictorSelect),#0);
 FillChar(PredictorCounts,SizeOf(PredictorCounts),#0);
 FillChar(PredictorChannels,SizeOf(PredictorChannels),#0);
 AllGroups:=aReader.ReadBit;
 CrosstalkOn:=aReader.ReadBit;
 PredictionOn:=aReader.ReadBit;
 if AllGroups then begin
  TCAllocation[0]:=aReader.Read(AllocationBits[fHeader.Configuration]);
  for Group:=1 to 11 do begin
   TCAllocation[Group]:=TCAllocation[0];
  end;
 end else begin
  for Group:=0 to 11 do begin
   TCAllocation[Group]:=aReader.Read(AllocationBits[fHeader.Configuration]);
  end;
 end;
 CrosstalkLR:=false;
 if CrosstalkOn then begin
  CrosstalkLR:=aReader.ReadBit;
  for Group:=0 to 11 do begin
   CrosstalkMode[Group]:=aReader.Read(CrosstalkBits[fHeader.Configuration]);
   if fHeader.SecondStereo then begin
    SecondStereoCrosstalk[Group]:=aReader.ReadBit;
   end;
  end;
 end;
 if fHeader.DematrixProcedure=3 then begin
  FillChar(TCAllocation,SizeOf(TCAllocation),#0);
 end;

 // Where the transmission channels take their samples from: by the mode of dynamic crosstalk; Lo or Ro by the channel
 // in it (left ones from Lo, right ones from Ro, center and mono surround as dyn_cross_LR says); in the second stereo
 // programme the right channel perhaps from the left
 for Channel:=0 to PasLLMAudioMPEGMultichannelExtensionChannels-1 do begin
  for Group:=0 to 11 do begin
   Sources[Channel,Group]:=-1;
  end;
 end;
 for Group:=0 to 11 do begin
  for Channel:=0 to fHeader.MainExtensionChannels-1 do begin
   case CrosstalkBits[fHeader.Configuration] of
    4:begin
     Source:=Crosstalk4[CrosstalkMode[Group],Channel];
    end;
    3:begin
     Source:=Crosstalk3[CrosstalkMode[Group],Channel];
    end;
    1:begin
     Source:=Crosstalk1[CrosstalkMode[Group] and 1];
    end;
    else begin
     Source:=-1;
    end;
   end;
   if Source=0 then begin
    case Roles[fHeader.Configuration,TCAllocation[Group],Channel] of
     0,3:begin
      if (Roles[fHeader.Configuration,TCAllocation[Group],Channel]=3) and
         (fHeader.Configuration in [TPasLLMAudioMPEGMultichannelConfiguration.ThreeOne,
                                    TPasLLMAudioMPEGMultichannelConfiguration.TwoOne]) then begin
       Source:=ord(CrosstalkLR);
      end else begin
       Source:=0;
      end;
     end;
     1,4:begin
      Source:=1;
     end;
     else begin
      Source:=ord(CrosstalkLR);
     end;
    end;
   end;
   Sources[Channel,Group]:=Source;
  end;
  if fHeader.SecondStereo and SecondStereoCrosstalk[Group] then begin
   Sources[fHeader.MainExtensionChannels+1,Group]:=fHeader.MainExtensionChannels+2;
  end;
 end;

 // Prediction in the subband groups below 8: two predictors, one from Lo and one from Ro, for every channel of the
 // extension that has its own samples and gives them to no other
 if PredictionOn then begin
  for Group:=0 to 7 do begin
   PredictorCounts[Group]:=0;
   for Channel:=0 to fHeader.MainExtensionChannels-1 do begin
    if Sources[Channel,Group]<0 then begin
     Known:=0;
     for Index:=0 to fHeader.MainExtensionChannels-1 do begin
      if Sources[Index,Group]=(Channel+2) then begin
       Known:=1;
      end;
     end;
     if Known=0 then begin
      PredictorChannels[Group,PredictorCounts[Group]]:=Channel;
      PredictorChannels[Group,PredictorCounts[Group]+1]:=Channel;
      inc(PredictorCounts[Group],2);
     end;
    end;
   end;
   PredictionGroups[Group]:=aReader.ReadBit;
   if PredictionGroups[Group] then begin
    for Predictor:=0 to PredictorCounts[Group]-1 do begin
     PredictorSelect[Group,Predictor]:=aReader.Read(2);
    end;
   end;
  end;
 end;

 // The allocation of the extension channels: none above subband 11 of a phantom center, that of the source under
 // dynamic crosstalk, else read
 LFEAllocation:=0;
 if fHeader.LFE then begin
  LFEAllocation:=aReader.Read(4);
 end;
 FillChar(fAllocation,SizeOf(fAllocation),#0);
 for Subband:=0 to Table.Subbands-1 do begin
  Group:=SubbandGroups[Subband];
  for Channel:=0 to Channels-1 do begin
   if (((fHeader.Center=3) and (Subband>=12)) and (Channel=0)) and
      (TPasLLMInt32(Roles[fHeader.Configuration,TCAllocation[Group],0])=ord(TPasLLMAudioMPEGMultichannelOutput.Center)) then begin
    fAllocation[Channel,Subband]:=0;
   end else begin
    Source:=Sources[Channel,Group];
    case Source of
     -1:begin
      fAllocation[Channel,Subband]:=Table.ReadAllocation(aReader,Subband);
     end;
     0,1:begin
      if assigned(aAllocation) then begin
       fAllocation[Channel,Subband]:=aAllocation^[Source,Subband];
      end else begin
       fAllocation[Channel,Subband]:=0;
      end;
     end;
     else begin
      fAllocation[Channel,Subband]:=fAllocation[Source-2,Subband];
     end;
    end;
   end;
  end;
 end;

 // Which parts have scalefactors of their own; the CRC ends here
 FillChar(SCFSI,SizeOf(SCFSI),#0);
 for Subband:=0 to Table.Subbands-1 do begin
  for Channel:=0 to Channels-1 do begin
   if fAllocation[Channel,Subband]<>0 then begin
    SCFSI[Channel,Subband]:=aReader.Read(2);
   end;
  end;
 end;
 if aReader.Overrun then begin
  exit;
 end;
 CRC:=PasLLMAudioMPEGCRC($ffff,aReader.Data,Start,fHeader.Bits);
 CRC:=PasLLMAudioMPEGCRC(CRC,aReader.Data,CRCEnd,aReader.Position-CRCEnd);
 if CRC<>TransmittedCRC then begin
  exit;
 end;

 // The predictors: delay and up to three coefficients, (c-127)/32
 FillChar(PredictorDelays,SizeOf(PredictorDelays),#0);
 FillChar(PredictorCoefficients,SizeOf(PredictorCoefficients),#0);
 if PredictionOn then begin
  for Group:=0 to 7 do begin
   if PredictionGroups[Group] then begin
    for Predictor:=0 to PredictorCounts[Group]-1 do begin
     if PredictorSelect[Group,Predictor]<>0 then begin
      PredictorDelays[Group,Predictor]:=aReader.Read(3);
      for Coefficient:=0 to PredictorSelect[Group,Predictor]-1 do begin
       PredictorCoefficients[Group,Predictor,Coefficient]:=TPasLLMDouble(TPasLLMInt32(aReader.Read(8))-127)/32.0;
      end;
     end;
    end;
   end;
  end;
 end;

 // The scalefactors
 LFEScalefactor:=0.0;
 if LFEAllocation<>0 then begin
  LFEScalefactor:=PasLLMAudioMPEGLayer12Scalefactor(aReader.Read(6));
 end;
 FillChar(fScalefactors,SizeOf(fScalefactors),#0);
 for Subband:=0 to Table.Subbands-1 do begin
  for Channel:=0 to Channels-1 do begin
   if fAllocation[Channel,Subband]<>0 then begin
    ReadScalefactors(SCFSI[Channel,Subband],@fScalefactors[Channel,Subband,0]);
   end;
  end;
 end;

 // The samples, twelve granules of three; the low frequency channel one sample a granule. Channels under dynamic
 // crosstalk have none of their own
 FillChar(fNormalized,SizeOf(fNormalized),#0);
 FillChar(fLFE,SizeOf(fLFE),#0);
 FillChar(Values,SizeOf(Values),#0);
 for Granule:=0 to 11 do begin
  if LFEAllocation<>0 then begin
   fLFE[Granule]:=PasLLMAudioMPEGLayer12Requantize(aReader.Read(LFEAllocation+1),(1 shl (LFEAllocation+1))-1)*LFEScalefactor;
  end;
  for Subband:=0 to Table.Subbands-1 do begin
   Group:=SubbandGroups[Subband];
   for Channel:=0 to Channels-1 do begin
    if (fAllocation[Channel,Subband]<>0) and (Sources[Channel,Group]<0) then begin
     PasLLMAudioMPEGLayer12Quantizer(fAllocation[Channel,Subband],Levels,Bits,Grouped);
     if Grouped then begin
      PasLLMAudioMPEGLayer12ReadSamples(aReader,fAllocation[Channel,Subband],@Values[0]);
     end else begin
      for Index:=0 to 2 do begin
       PasLLMAudioMPEGLayer12ReadSamples(aReader,fAllocation[Channel,Subband],@Values[Index]);
      end;
     end;
     for Index:=0 to 2 do begin
      fNormalized[Channel][(Granule*3)+Index,Subband]:=Values[Index];
     end;
    end;
   end;
  end;
 end;

 // The multilingual channels, coded alike with the table of their sampling frequency: 12 granules, or 6 at half of
 // it, whose parts of the scalefactors are a third of them each
 if fHeader.MultilingualHalfRate then begin
  MultilingualTable.Assign(PasLLMAudioMPEGBitAllocationLayer2MPEG2,30);
  Granules:=6;
 end else begin
  MultilingualTable:=Table;
  Granules:=12;
 end;
 fMultilingualSlots:=Granules*3;
 FillChar(fMultilingual,SizeOf(fMultilingual),#0);
 if (fHeader.MultilingualChannels>0) and not fHeader.MultilingualLayer3 then begin
  FillChar(MultilingualAllocation,SizeOf(MultilingualAllocation),#0);
  FillChar(MultilingualSCFSI,SizeOf(MultilingualSCFSI),#0);
  FillChar(MultilingualScalefactors,SizeOf(MultilingualScalefactors),#0);
  for Subband:=0 to MultilingualTable.Subbands-1 do begin
   for Channel:=0 to fHeader.MultilingualChannels-1 do begin
    MultilingualAllocation[Channel,Subband]:=MultilingualTable.ReadAllocation(aReader,Subband);
   end;
  end;
  for Subband:=0 to MultilingualTable.Subbands-1 do begin
   for Channel:=0 to fHeader.MultilingualChannels-1 do begin
    if MultilingualAllocation[Channel,Subband]<>0 then begin
     MultilingualSCFSI[Channel,Subband]:=aReader.Read(2);
    end;
   end;
  end;
  for Subband:=0 to MultilingualTable.Subbands-1 do begin
   for Channel:=0 to fHeader.MultilingualChannels-1 do begin
    if MultilingualAllocation[Channel,Subband]<>0 then begin
     ReadScalefactors(MultilingualSCFSI[Channel,Subband],@MultilingualScalefactors[Channel,Subband,0]);
    end;
   end;
  end;
  for Granule:=0 to Granules-1 do begin
   Part:=(Granule*3) div Granules;
   for Subband:=0 to MultilingualTable.Subbands-1 do begin
    for Channel:=0 to fHeader.MultilingualChannels-1 do begin
     if MultilingualAllocation[Channel,Subband]<>0 then begin
      PasLLMAudioMPEGLayer12Quantizer(MultilingualAllocation[Channel,Subband],Levels,Bits,Grouped);
      if Grouped then begin
       PasLLMAudioMPEGLayer12ReadSamples(aReader,MultilingualAllocation[Channel,Subband],@Values[0]);
      end else begin
       for Index:=0 to 2 do begin
        PasLLMAudioMPEGLayer12ReadSamples(aReader,MultilingualAllocation[Channel,Subband],@Values[Index]);
       end;
      end;
      for Index:=0 to 2 do begin
       fMultilingual[Channel][(Granule*3)+Index,Subband]:=Values[Index]*MultilingualScalefactors[Channel,Subband,Part];
      end;
     end;
    end;
   end;
  end;
 end;
 if aReader.Overrun then begin
  exit;
 end;

 // Dynamic crosstalk: the samples of the source before its scalefactors; then every channel with its own scalefactors
 for Channel:=0 to Channels-1 do begin
  for Subband:=0 to Table.Subbands-1 do begin
   Source:=Sources[Channel,SubbandGroups[Subband]];
   if Source>=0 then begin
    for Slot:=0 to 35 do begin
     fNormalized[Channel][Slot,Subband]:=NormalizedOf(Source)^[Slot,Subband];
    end;
   end;
  end;
 end;
 FillChar(fScaled,SizeOf(fScaled),#0);
 for Channel:=0 to Channels-1 do begin
  for Subband:=0 to Table.Subbands-1 do begin
   if fAllocation[Channel,Subband]<>0 then begin
    for Slot:=0 to 35 do begin
     fScaled[Channel][Slot,Subband]:=fNormalized[Channel][Slot,Subband]*fScalefactors[Channel,Subband,Slot div 12];
    end;
   end;
  end;
 end;

 // Prediction: to the prediction error, what the predictors make of Lo and Ro, each delayed and with up to three
 // coefficients; the first predictor of a channel works on Lo, the second on Ro
 if PredictionOn then begin
  for Group:=0 to 7 do begin
   if PredictionGroups[Group] then begin
    Subband:=Group;
    for Predictor:=0 to PredictorCounts[Group]-1 do begin
     if PredictorSelect[Group,Predictor]<>0 then begin
      Channel:=PredictorChannels[Group,Predictor];
      Source:=Predictor and 1;
      Delay:=PredictorDelays[Group,Predictor];
      for Slot:=0 to 35 do begin
       Sum:=0.0;
       for Coefficient:=0 to 2 do begin
        Sum:=Sum+(PredictorCoefficients[Group,Predictor,Coefficient]*Compatible(Source,(Slot-Delay)-Coefficient,Subband));
       end;
       fScaled[Channel][Slot,Subband]:=fScaled[Channel][Slot,Subband]+Sum;
      end;
     end;
    end;
   end;
  end;
 end;
 for Slot:=0 to 8 do begin
  for Subband:=0 to 7 do begin
   fHistory[0,Slot,Subband]:=aLo^[27+Slot,Subband];
   fHistory[1,Slot,Subband]:=aRo^[27+Slot,Subband];
  end;
 end;

 // The downmix, for dematrixing: Lo = L + C + LS (+ S), Ro = R + C + RS (+ S) in the weighted signals; with procedure
 // 2 the surround enters as jS = (jLS + jRS)/2, taken from Lo and added to Ro
 FillChar(Weights,SizeOf(Weights),#0);
 Weights[0,TPasLLMAudioMPEGMultichannelOutput.Left]:=1.0;
 Weights[1,TPasLLMAudioMPEGMultichannelOutput.Right]:=1.0;
 Weights[0,TPasLLMAudioMPEGMultichannelOutput.Center]:=1.0;
 Weights[1,TPasLLMAudioMPEGMultichannelOutput.Center]:=1.0;
 if fHeader.Configuration in [TPasLLMAudioMPEGMultichannelConfiguration.ThreeOne,
                              TPasLLMAudioMPEGMultichannelConfiguration.TwoOne] then begin
  if fHeader.DematrixProcedure=2 then begin
   Weights[0,TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=-1.0;
  end else begin
   Weights[0,TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=1.0;
  end;
  Weights[1,TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=1.0;
 end else begin
  if fHeader.DematrixProcedure=2 then begin
   Weights[0,TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=-0.5;
   Weights[0,TPasLLMAudioMPEGMultichannelOutput.RightSurround]:=-0.5;
   Weights[1,TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=0.5;
   Weights[1,TPasLLMAudioMPEGMultichannelOutput.RightSurround]:=0.5;
  end else begin
   Weights[0,TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=1.0;
   Weights[1,TPasLLMAudioMPEGMultichannelOutput.RightSurround]:=1.0;
  end;
 end;

 // De-normalization: the inverse weighting and the factor that undoes the attenuation of the downmix
 for Output:=low(TPasLLMAudioMPEGMultichannelOutput) to high(TPasLLMAudioMPEGMultichannelOutput) do begin
  Denormalization[Output]:=1.0;
 end;
 case fHeader.DematrixProcedure of
  0,2:begin
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.Left]:=1.0+SquareRoot2;
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.Right]:=1.0+SquareRoot2;
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.Center]:=SquareRoot2*(1.0+SquareRoot2);
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=SquareRoot2*(1.0+SquareRoot2);
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.RightSurround]:=SquareRoot2*(1.0+SquareRoot2);
  end;
  1:begin
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.Left]:=1.5+(0.5*SquareRoot2);
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.Right]:=1.5+(0.5*SquareRoot2);
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.Center]:=SquareRoot2*(1.5+(0.5*SquareRoot2));
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.LeftSurround]:=2.0*(1.5+(0.5*SquareRoot2));
   Denormalization[TPasLLMAudioMPEGMultichannelOutput.RightSurround]:=2.0*(1.5+(0.5*SquareRoot2));
  end;
  else begin
  end;
 end;

 // Subband by subband: the transmitted channels in their place, the two others of the main programme out of Lo and
 // Ro, solving the downmix for them; with procedure 3 Lo and Ro are left and right themselves
 FillChar(fOutputs,SizeOf(fOutputs),#0);
 FillChar(Role,SizeOf(Role),#0);
 FillChar(UnknownRoles,SizeOf(UnknownRoles),#0);
 for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
  Group:=SubbandGroups[Subband];
  for Output:=low(TPasLLMAudioMPEGMultichannelOutput) to high(TPasLLMAudioMPEGMultichannelOutput) do begin
   IsKnown[Output]:=false;
  end;
  for Channel:=0 to Channels-1 do begin
   Role[Channel]:=Roles[fHeader.Configuration,TCAllocation[Group],Channel];
   if Role[Channel]<>RoleNone then begin
    Output:=TPasLLMAudioMPEGMultichannelOutput(Role[Channel]);
    IsKnown[Output]:=true;
    for Slot:=0 to 35 do begin
     fOutputs[Output][Slot,Subband]:=fScaled[Channel][Slot,Subband];
    end;
   end;
  end;
  if (fHeader.DematrixProcedure=3) or (fHeader.Configuration=TPasLLMAudioMPEGMultichannelConfiguration.OneZero) then begin
   for Slot:=0 to 35 do begin
    fOutputs[TPasLLMAudioMPEGMultichannelOutput.Left][Slot,Subband]:=aLo^[Slot,Subband];
    if fHeader.Configuration<>TPasLLMAudioMPEGMultichannelConfiguration.OneZero then begin
     fOutputs[TPasLLMAudioMPEGMultichannelOutput.Right][Slot,Subband]:=aRo^[Slot,Subband];
    end;
   end;
  end else begin

   // The two channels of the main programme that are not transmitted
   Unknowns:=0;
   for Output:=TPasLLMAudioMPEGMultichannelOutput.Left to TPasLLMAudioMPEGMultichannelOutput.RightSurround do begin
    if (fHeader.Present(Output) and (not IsKnown[Output])) and (Unknowns<2) then begin
     UnknownRoles[Unknowns]:=ord(Output);
     inc(Unknowns);
    end;
   end;
   if Unknowns=2 then begin
    LeftWeight0:=Weights[0,TPasLLMAudioMPEGMultichannelOutput(UnknownRoles[0])];
    LeftWeight1:=Weights[0,TPasLLMAudioMPEGMultichannelOutput(UnknownRoles[1])];
    RightWeight0:=Weights[1,TPasLLMAudioMPEGMultichannelOutput(UnknownRoles[0])];
    RightWeight1:=Weights[1,TPasLLMAudioMPEGMultichannelOutput(UnknownRoles[1])];
    Determinant:=(LeftWeight0*RightWeight1)-(LeftWeight1*RightWeight0);
    for Slot:=0 to 35 do begin
     LeftSide:=aLo^[Slot,Subband];
     RightSide:=aRo^[Slot,Subband];
     for Output:=TPasLLMAudioMPEGMultichannelOutput.Left to TPasLLMAudioMPEGMultichannelOutput.RightSurround do begin
      if IsKnown[Output] then begin
       LeftSide:=LeftSide-(Weights[0,Output]*fOutputs[Output][Slot,Subband]);
       RightSide:=RightSide-(Weights[1,Output]*fOutputs[Output][Slot,Subband]);
      end;
     end;
     if abs(Determinant)>DeterminantEpsilon then begin
      Solution0:=((LeftSide*RightWeight1)-(LeftWeight1*RightSide))/Determinant;
      Solution1:=((LeftWeight0*RightSide)-(LeftSide*RightWeight0))/Determinant;
     end else begin

      // Both surround channels with procedure 2: the downmix only knows their sum, so both are the same, halfway
      // between what Lo and Ro say
      Solution0:=0.5*((LeftSide/(LeftWeight0+LeftWeight1))+(RightSide/(RightWeight0+RightWeight1)));
      Solution1:=Solution0;

     end;
     fOutputs[TPasLLMAudioMPEGMultichannelOutput(UnknownRoles[0])][Slot,Subband]:=Solution0;
     fOutputs[TPasLLMAudioMPEGMultichannelOutput(UnknownRoles[1])][Slot,Subband]:=Solution1;
    end;
   end;

  end;
 end;

 // De-normalized
 for Output:=TPasLLMAudioMPEGMultichannelOutput.Left to TPasLLMAudioMPEGMultichannelOutput.RightSurround do begin
  if fHeader.Present(Output) and (Denormalization[Output]<>1.0) then begin
   for Slot:=0 to 35 do begin
    for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
     fOutputs[Output][Slot,Subband]:=fOutputs[Output][Slot,Subband]*Denormalization[Output];
    end;
   end;
  end;
 end;

 fSoundHeader:=fHeader;
 result:=true;
end;

{ TPasLLMAudioMPEGMultichannelLayer3 }

constructor TPasLLMAudioMPEGMultichannelLayer3.Create;
begin
 inherited Create;
 fReservoirBytes:=0;
 FillChar(fScalefactors,SizeOf(fScalefactors),#0);
 FillChar(fMultilingualScalefactors,SizeOf(fMultilingualScalefactors),#0);
 FillChar(fOverlap,SizeOf(fOverlap),#0);
 FillChar(fMultilingualOverlap,SizeOf(fMultilingualOverlap),#0);
 FillChar(fLFEOverlap,SizeOf(fLFEOverlap),#0);
end;

destructor TPasLLMAudioMPEGMultichannelLayer3.Destroy;
begin
 inherited Destroy;
end;

procedure TPasLLMAudioMPEGMultichannelLayer3.Reset;
begin
 inherited Reset;
 fReservoirBytes:=0;
 FillChar(fScalefactors,SizeOf(fScalefactors),#0);
 FillChar(fMultilingualScalefactors,SizeOf(fMultilingualScalefactors),#0);
 FillChar(fOverlap,SizeOf(fOverlap),#0);
 FillChar(fMultilingualOverlap,SizeOf(fMultilingualOverlap),#0);
 FillChar(fLFEOverlap,SizeOf(fLFEOverlap),#0);
end;

function TPasLLMAudioMPEGMultichannelLayer3.Decode(const aBase:TPasLLMAudioMPEGHeader;const aData:PPasLLMUInt8Array;
                                                   const aFirst,aBits:TPasLLMSizeInt;const aLayer3:TPasLLMAudioMPEGLayer3Decoder):boolean;
var Reader,MainReader:TPasLLMAudioMPEGBitReader;
    CRCEnd,PayloadStart,Start:TPasLLMSizeInt;
    CRC,TransmittedCRC:TPasLLMUInt32;
    MainDataBegin,Granule,Channel,TC,Group,Groups,Band,Entry,Index,Line,Source,Coefficient,DematrixLength,
    PayloadBytes,Back,Count,PackedLines,First,Last,Unknown,MultilingualChannel,Range,Term,LineOffset,Row,Sample,
    Value:TPasLLMInt32;
    SegmentListPresent,TCPresent,NoDefault,Repeated:array[0..1,2..6] of boolean;
    BlockTypes:array[0..1,2..6] of TPasLLMInt32;
    DematrixSelects:array[0..14] of TPasLLMInt32;
    Sources,Attenuations:TPasLLMAudioMPEGMultichannelGroupValues;
    AttenuationRanges,AttenuationScales:array[0..1,2..6] of TPasLLMInt32;
    DataPresent:TPasLLMAudioMPEGMultichannelPresence;
    Carrier:array[0..1,2..6,0..14] of boolean;
    MatrixAttenuationPresent,PredictionOn:boolean;
    MatrixLeft,MatrixRight:TPasLLMAudioMPEGMultichannelGroupValues;
    PredictionGroups:array[0..14] of boolean;
    PredictionSelect:array[0..14,0..9] of boolean;
    PredictionValues:array[0..14,0..9] of TPasLLMDouble;
    PredictionCounts:array[0..14] of TPasLLMInt32;
    PredictionTargets,PredictionSources:array[0..14,0..9] of TPasLLMInt32;
    SCFSI:array[2..6,0..3] of boolean;
    Infos:array[0..1,2..6] of TPasLLMAudioMPEGLayer3GranuleInfo;
    LFELength,LFEGain,LFETable:TPasLLMInt32;
    MultilingualHeader:TPasLLMAudioMPEGHeader;
    Quantized:TPasLLMAudioMPEGLayer3Quantized;
    PackedWidths:array[0..PasLLMAudioMPEGLayer3MaximumBands] of TPasLLMUInt8;
    PackedPlaces:array[0..PasLLMAudioMPEGLayer3MaximumBands-1] of TPasLLMInt32;
    PackedSpectrum:TPasLLMAudioMPEGLayer3Spectrum;
    PackedBands:array[0..PasLLMAudioMPEGLayer3MaximumBands-1] of TPasLLMInt32;
    TCSpectra:array[0..1,2..6] of TPasLLMAudioMPEGLayer3Spectrum;
    Spectra:array[2..6] of TPasLLMAudioMPEGLayer3Spectrum;
    Known:array[2..6] of boolean;
    Weights:array[0..1,2..6] of TPasLLMDouble;
    Info:TPasLLMAudioMPEGLayer3GranuleInfo;
    Output:TPasLLMAudioMPEGMultichannelOutput;
    Alpha,Beta,Gamma,Factor,Base,Gain,Sum,LeftSide,RightSide,Determinant,Solution:TPasLLMDouble;
    LFEValues:array[0..1,0..5] of TPasLLMDouble;
    LFETransformed:array[0..5] of TPasLLMDouble;
    LFEWindowed:array[0..11] of TPasLLMDouble;
    UnknownChannels:array[0..1] of TPasLLMInt32;
    Pair:array[0..1] of TPasLLMInt32;
    Coefficients:array[0..1,0..1] of TPasLLMDouble;
    Sides,Values:array[0..1] of TPasLLMDouble;
    Equation:TPasLLMInt32;
    MultilingualGranules:TPasLLMInt32;
    MultilingualSCFSI:array[0..PasLLMAudioMPEGMultilingualChannels-1] of TPasLLMInt32;
    MultilingualInfos:array[0..1,0..PasLLMAudioMPEGMultilingualChannels-1] of TPasLLMAudioMPEGLayer3GranuleInfo;

 // Whether channel aChannel (2 L, 3 R, 4 C, 5 LS or S or L2, 6 RS or R2) is in the presentation
 function ChannelPresent(const aChannel:TPasLLMInt32):boolean;
 begin
  case aChannel of
   2,3:begin
    result:=true;
   end;
   4:begin
    result:=fHeader.Center<>0;
   end;
   5:begin
    result:=fHeader.Surround<>0;
   end;
   else begin
    result:=fHeader.Surround>=2;
   end;
  end;
 end;

 // The scalefactor band groups of a channel's block type
 function GroupCount(const aBlockType:TPasLLMInt32):TPasLLMInt32;
 begin
  if aBlockType=2 then begin
   result:=12;
  end else begin
   result:=15;
  end;
 end;

 // The first and the last scalefactor band of a group; none (the last before the first) for a group the block type
 // does not have
 procedure GroupBands(const aBlockType,aGroup:TPasLLMInt32;out aFirst,aLast:TPasLLMInt32);
 begin
  if (aGroup<0) or (aGroup>=GroupCount(aBlockType)) then begin
   aFirst:=0;
   aLast:=-1;
  end else if aBlockType=2 then begin
   aFirst:=ShortGroupFirst[aGroup];
   aLast:=ShortGroupFirst[aGroup+1]-1;
  end else begin
   aFirst:=LongGroupFirst[aGroup];
   aLast:=LongGroupFirst[aGroup+1]-1;
  end;
 end;

 // The lines of a group, in the order of coding, for the layout of aInfo: from aFirst below aLast
 procedure GroupLines(const aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;const aGroup:TPasLLMInt32;out aFirstLine,aEndLine:TPasLLMInt32);
 var FirstBand,LastBand,Entry,Line,EntryBand:TPasLLMInt32;
 begin
  GroupBands(aInfo.BlockType,aGroup,FirstBand,LastBand);
  aFirstLine:=0;
  aEndLine:=0;
  Line:=0;
  Entry:=0;
  while aInfo.Bands^[Entry]<>0 do begin
   if aInfo.BlockType=2 then begin
    EntryBand:=Entry div 3;
   end else begin
    EntryBand:=Entry;
   end;
   if EntryBand=FirstBand then begin
    if (aInfo.BlockType<>2) or ((Entry mod 3)=0) then begin
     aFirstLine:=Line;
    end;
   end;
   inc(Line,aInfo.Bands^[Entry]);
   if EntryBand<=LastBand then begin
    aEndLine:=Line;
   end;
   inc(Entry);
  end;
  aEndLine:=Min(aEndLine,PasLLMAudioMPEGLayer3Lines);
 end;

 // A segment list of granule aGranule and channel aChannel from the group of dematrix_length on: segments of groups
 // from one source each, scaled down where that is another transmitted channel; the groups after the list are silent
 procedure ReadSegmentList(const aGranule,aChannel:TPasLLMInt32);
 var Group,Count,Length,Source,Index:TPasLLMInt32;
 begin
  Count:=GroupCount(BlockTypes[aGranule,aChannel]);
  AttenuationRanges[aGranule,aChannel]:=Reader.Read(2);
  AttenuationScales[aGranule,aChannel]:=Reader.Read(1);
  for Group:=DematrixLength to 14 do begin
   Sources[aGranule,aChannel,Group]:=-1;
  end;
  Group:=DematrixLength;
  while Group<Count do begin
   Length:=Reader.Read(4);
   if Length=0 then begin
    break;
   end;
   Source:=Reader.Read(3);
   for Index:=Group to (Group+Length)-1 do begin
    if Index<=14 then begin
     Sources[aGranule,aChannel,Index]:=Source;
    end;
    if (Source<>7) and (Source<>aChannel) then begin
     Value:=Reader.Read(2+AttenuationRanges[aGranule,aChannel]);
     if Index<=14 then begin
      Attenuations[aGranule,aChannel,Index]:=Value;
     end;
    end;
   end;
   inc(Group,Length);
  end;
 end;

 // The side information of a transmitted channel: as in MPEG-1, but without window switching, whose block type the
 // composite status has given, and without mixed blocks
 procedure ReadGranuleInfo(var aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;const aBlockType:TPasLLMInt32);
 begin
  FillChar(aInfo,SizeOf(aInfo),#0);
  aInfo.Part23Length:=Reader.Read(12);
  aInfo.BigValues:=Min(TPasLLMInt32(Reader.Read(9)),288);
  aInfo.GlobalGain:=Reader.Read(8);
  aInfo.ScalefacCompress:=Reader.Read(4);
  aInfo.BlockType:=aBlockType;
  aInfo.MixedBlock:=false;
  if aBlockType<>0 then begin
   aInfo.TableSelect[0]:=Reader.Read(5);
   aInfo.TableSelect[1]:=Reader.Read(5);
   if aBlockType=2 then begin
    aInfo.SubblockGain[0]:=Reader.Read(3);
    aInfo.SubblockGain[1]:=Reader.Read(3);
    aInfo.SubblockGain[2]:=Reader.Read(3);
    aInfo.Region0Count:=8;
   end else begin
    aInfo.Region0Count:=7;
   end;
   aInfo.Region1Count:=36;
  end else begin
   aInfo.TableSelect[0]:=Reader.Read(5);
   aInfo.TableSelect[1]:=Reader.Read(5);
   aInfo.TableSelect[2]:=Reader.Read(5);
   aInfo.Region0Count:=Reader.Read(4);
   aInfo.Region1Count:=Reader.Read(3);
  end;
  aInfo.Preflag:=Reader.ReadBit;
  aInfo.ScalefacScale:=Reader.Read(1);
  aInfo.Count1Table:=Reader.Read(1);
  aInfo.SetLayout(aBase);
 end;

 // The side information of the multilingual channels: as in MPEG-1 (or at half the sampling frequency as in MPEG-2),
 // without main_data_begin and the private bits
 procedure ReadMultilingualSide;
 var Granule,Channel:TPasLLMInt32;
     Info:PPasLLMAudioMPEGLayer3GranuleInfo;
 begin
  FillChar(MultilingualInfos,SizeOf(MultilingualInfos),#0);
  FillChar(MultilingualSCFSI,SizeOf(MultilingualSCFSI),#0);
  if MultilingualHeader.IsMPEG1 then begin
   MultilingualGranules:=2;
   for Channel:=0 to fHeader.MultilingualChannels-1 do begin
    MultilingualSCFSI[Channel]:=Reader.Read(4);
   end;
  end else begin
   MultilingualGranules:=1;
  end;
  for Granule:=0 to MultilingualGranules-1 do begin
   for Channel:=0 to fHeader.MultilingualChannels-1 do begin
    Info:=@MultilingualInfos[Granule,Channel];
    Info^.Part23Length:=Reader.Read(12);
    Info^.BigValues:=Min(TPasLLMInt32(Reader.Read(9)),288);
    Info^.GlobalGain:=Reader.Read(8);
    if MultilingualHeader.IsMPEG1 then begin
     Info^.ScalefacCompress:=Reader.Read(4);
    end else begin
     Info^.ScalefacCompress:=Reader.Read(9);
    end;
    if Reader.ReadBit then begin
     Info^.BlockType:=Max(1,TPasLLMInt32(Reader.Read(2)));
     Info^.MixedBlock:=Reader.ReadBit;
     Info^.TableSelect[0]:=Reader.Read(5);
     Info^.TableSelect[1]:=Reader.Read(5);
     Info^.TableSelect[2]:=0;
     Info^.SubblockGain[0]:=Reader.Read(3);
     Info^.SubblockGain[1]:=Reader.Read(3);
     Info^.SubblockGain[2]:=Reader.Read(3);
     if (Info^.BlockType=2) and not Info^.MixedBlock then begin
      Info^.Region0Count:=8;
     end else begin
      Info^.Region0Count:=7;
     end;
     Info^.Region1Count:=36;
    end else begin
     Info^.BlockType:=0;
     Info^.MixedBlock:=false;
     Info^.TableSelect[0]:=Reader.Read(5);
     Info^.TableSelect[1]:=Reader.Read(5);
     Info^.TableSelect[2]:=Reader.Read(5);
     Info^.Region0Count:=Reader.Read(4);
     Info^.Region1Count:=Reader.Read(3);
    end;
    if MultilingualHeader.IsMPEG1 then begin
     Info^.Preflag:=Reader.ReadBit;
    end;
    Info^.ScalefacScale:=Reader.Read(1);
    Info^.Count1Table:=Reader.Read(1);
    Info^.SetLayout(MultilingualHeader);
   end;
  end;
 end;

 // The scalefactors of transmitted channel aTC in granule aGranule, of its aEntries packed band entries as if they
 // were the bands of a granule of MPEG-1: slen1 for the first 11 of them (6 in short blocks, three windows each) and
 // slen2 for those after, the groups of scfsi counted alike; only the band that has none in MPEG-1 (21 of the long,
 // 12 of the short ones) has none here either
 procedure ReadTCScalefactors(const aGranule,aTC,aEntries:TPasLLMInt32);
 var Slen1,Slen2,Group,Bits,Entry:TPasLLMInt32;
     Info:PPasLLMAudioMPEGLayer3GranuleInfo;
 begin
  Info:=@Infos[aGranule,aTC];
  Slen1:=PasLLMAudioMPEGLayer3ScalefactorCompress[Info^.ScalefacCompress] shr 2;
  Slen2:=PasLLMAudioMPEGLayer3ScalefactorCompress[Info^.ScalefacCompress] and 3;
  if Info^.BlockType=2 then begin

   // Short blocks: per window
   FillChar(fScalefactors[aTC],SizeOf(fScalefactors[aTC]),#0);
   for Entry:=0 to Min(aEntries,PasLLMAudioMPEGLayer3MaximumBands)-1 do begin
    if PackedBands[Entry]>=12 then begin
     Bits:=0;
    end else if (Entry div 3)<6 then begin
     Bits:=Slen1;
    end else begin
     Bits:=Slen2;
    end;
    if Bits>0 then begin
     fScalefactors[aTC].Values[Entry]:=Reader.Read(Bits);
    end;
   end;

  end else begin

   // Long blocks: in granule 1 the groups scfsi names keep those of granule 0
   for Entry:=0 to Min(aEntries,PasLLMAudioMPEGLayer3MaximumBands)-1 do begin
    if Entry<=5 then begin
     Group:=0;
    end else if Entry<=10 then begin
     Group:=1;
    end else if Entry<=15 then begin
     Group:=2;
    end else begin
     Group:=3;
    end;
    if (aGranule=0) or not SCFSI[aTC,Group] then begin
     if PackedBands[Entry]>=21 then begin
      Bits:=0;
     end else if Entry<11 then begin
      Bits:=Slen1;
     end else begin
      Bits:=Slen2;
     end;
     if Bits>0 then begin
      fScalefactors[aTC].Values[Entry]:=Reader.Read(Bits);
     end else begin
      fScalefactors[aTC].Values[Entry]:=0;
     end;
    end;
   end;
   for Entry:=aEntries to PasLLMAudioMPEGLayer3MaximumBands-1 do begin
    fScalefactors[aTC].Values[Entry]:=0;
   end;

  end;
 end;

begin
 result:=false;
 Reader.Initialize(aData,((aFirst+aBits)+7) shr 3);
 Reader.Position:=aFirst;
 Reader.Limit:=aFirst+aBits;

 // The header and its CRC
 fHeader.Read(Reader,aBase);
 TransmittedCRC:=Reader.Read(16);
 CRCEnd:=Reader.Position;

 // The composite status: where its main data begins, and for every channel and granule whether it has a segment list
 // and a transmitted channel, and its block type
 MainDataBegin:=Reader.Read(11);
 FillChar(SegmentListPresent,SizeOf(SegmentListPresent),#0);
 FillChar(TCPresent,SizeOf(TCPresent),#0);
 FillChar(BlockTypes,SizeOf(BlockTypes),#0);
 for Granule:=0 to 1 do begin
  for Channel:=2 to 3 do begin
   SegmentListPresent[Granule,Channel]:=Reader.ReadBit;
   TCPresent[Granule,Channel]:=Reader.ReadBit;
   BlockTypes[Granule,Channel]:=Reader.Read(2);
  end;
 end;
 if fHeader.Center<>0 then begin
  for Granule:=0 to 1 do begin
   SegmentListPresent[Granule,4]:=Reader.ReadBit;
   TCPresent[Granule,4]:=Reader.ReadBit;
   BlockTypes[Granule,4]:=Reader.Read(2);
  end;
 end;
 if fHeader.Surround=1 then begin
  for Granule:=0 to 1 do begin
   SegmentListPresent[Granule,5]:=Reader.ReadBit;
   TCPresent[Granule,5]:=Reader.ReadBit;
   BlockTypes[Granule,5]:=Reader.Read(2);
  end;
 end else if fHeader.Surround>=2 then begin
  for Granule:=0 to 1 do begin
   for Channel:=5 to 6 do begin
    SegmentListPresent[Granule,Channel]:=Reader.ReadBit;
    TCPresent[Granule,Channel]:=Reader.ReadBit;
    BlockTypes[Granule,Channel]:=Reader.Read(2);
   end;
  end;
 end;

 // The groups below dematrix_length: the channels dematrix_select names are dematrixed, the others their own, in both
 // granules
 FillChar(Sources,SizeOf(Sources),#0);
 FillChar(Attenuations,SizeOf(Attenuations),#0);
 FillChar(AttenuationRanges,SizeOf(AttenuationRanges),#0);
 FillChar(AttenuationScales,SizeOf(AttenuationScales),#0);
 FillChar(DematrixSelects,SizeOf(DematrixSelects),#0);
 if fHeader.DematrixProcedure<>3 then begin
  DematrixLength:=Reader.Read(4);
 end else begin
  DematrixLength:=0;
 end;
 DematrixLength:=Min(DematrixLength,15);
 for Group:=0 to DematrixLength-1 do begin
  if fHeader.Configuration in [TPasLLMAudioMPEGMultichannelConfiguration.ThreeTwo,
                               TPasLLMAudioMPEGMultichannelConfiguration.ThreeOne,
                               TPasLLMAudioMPEGMultichannelConfiguration.TwoTwo] then begin
   DematrixSelects[Group]:=DematrixSelect4[Reader.Read(4)];
  end else begin
   Value:=DematrixSelect3[Reader.Read(3)];
   DematrixSelects[Group]:=Value and 3;
   if (Value and 4)<>0 then begin
    if fHeader.Configuration=TPasLLMAudioMPEGMultichannelConfiguration.ThreeZero then begin
     DematrixSelects[Group]:=DematrixSelects[Group] or 4;
    end else begin
     DematrixSelects[Group]:=DematrixSelects[Group] or 8;
    end;
   end;
   DematrixSelects[Group]:=DematrixSelects[Group] shl 2;
  end;
  for Granule:=0 to 1 do begin
   for Channel:=2 to 6 do begin
    if (DematrixSelects[Group] and (1 shl Channel))<>0 then begin
     Sources[Granule,Channel,Group]:=7;
    end else begin
     Sources[Granule,Channel,Group]:=Channel;
    end;
   end;
  end;
 end;

 // The segment lists: none means dematrixed, the default its own transmitted channel, in granule 1 perhaps that of
 // granule 0
 FillChar(NoDefault,SizeOf(NoDefault),#0);
 FillChar(Repeated,SizeOf(Repeated),#0);
 for Granule:=0 to 1 do begin
  for Channel:=2 to 6 do begin
   for Group:=DematrixLength to 14 do begin
    if SegmentListPresent[Granule,Channel] then begin
     Sources[Granule,Channel,Group]:=Channel;
    end else begin
     Sources[Granule,Channel,Group]:=7;
    end;
   end;
   if ChannelPresent(Channel) and SegmentListPresent[Granule,Channel] then begin
    NoDefault[Granule,Channel]:=Reader.ReadBit;
    if NoDefault[Granule,Channel] then begin
     if ((Granule=1) and SegmentListPresent[0,Channel]) and NoDefault[0,Channel] then begin
      Repeated[1,Channel]:=Reader.ReadBit;
      if Repeated[1,Channel] then begin
       for Group:=0 to 14 do begin
        Sources[1,Channel,Group]:=Sources[0,Channel,Group];
        Attenuations[1,Channel,Group]:=Attenuations[0,Channel,Group];
       end;
       AttenuationRanges[1,Channel]:=AttenuationRanges[0,Channel];
       AttenuationScales[1,Channel]:=AttenuationScales[0,Channel];
      end else begin
       ReadSegmentList(Granule,Channel);
      end;
     end else begin
      ReadSegmentList(Granule,Channel);
     end;
    end;
   end;
  end;
 end;
 if fHeader.DematrixProcedure=3 then begin
  for Granule:=0 to 1 do begin
   for Group:=0 to 14 do begin
    Sources[Granule,2,Group]:=0;
    Sources[Granule,3,Group]:=1;
   end;
  end;
 end;

 // Which bands of which transmitted channel are coded: those some channel takes from it; and which of them carry
 // another channel too (joint stereo)
 FillChar(DataPresent,SizeOf(DataPresent),#0);
 FillChar(Carrier,SizeOf(Carrier),#0);
 for Granule:=0 to 1 do begin
  for Channel:=2 to 6 do begin
   if ChannelPresent(Channel) then begin
    for Group:=0 to GroupCount(BlockTypes[Granule,Channel])-1 do begin
     Source:=Sources[Granule,Channel,Group];
     if (Source>=2) and (Source<=6) then begin
      GroupBands(BlockTypes[Granule,Source],Group,First,Last);
      for Band:=First to Min(Last,21) do begin
       DataPresent[Granule,Source,Band]:=true;
      end;
      if Source<>Channel then begin
       Carrier[Granule,Source,Group]:=true;
      end;
     end;
    end;
   end;
  end;
 end;

 // Prediction: for each group one bit per possible coefficient - for each channel whose band of the group is coded in
 // a granule, one from Lo and one from Ro for the center, the mono surround and joint stereo carriers, else one from
 // its own side - then their values
 FillChar(PredictionGroups,SizeOf(PredictionGroups),#0);
 FillChar(PredictionSelect,SizeOf(PredictionSelect),#0);
 FillChar(PredictionValues,SizeOf(PredictionValues),#0);
 FillChar(PredictionCounts,SizeOf(PredictionCounts),#0);
 FillChar(PredictionTargets,SizeOf(PredictionTargets),#0);
 FillChar(PredictionSources,SizeOf(PredictionSources),#0);
 PredictionOn:=Reader.ReadBit;
 if PredictionOn then begin
  for Group:=0 to 14 do begin
   for Channel:=2 to 6 do begin
    if ChannelPresent(Channel) and not ((BlockTypes[0,Channel]=2) and (Group>11)) then begin
     GroupBands(BlockTypes[0,Channel],Group,First,Last);
     First:=Min(First,21);
     if DataPresent[0,Channel,First] or DataPresent[1,Channel,First] then begin
      if (((Channel=4) or ((Channel=5) and (fHeader.Surround=1))) or Carrier[0,Channel,Group]) or Carrier[1,Channel,Group] then begin
       for Source:=0 to 1 do begin
        PredictionTargets[Group,PredictionCounts[Group]]:=Channel;
        PredictionSources[Group,PredictionCounts[Group]]:=Source;
        inc(PredictionCounts[Group]);
       end;
      end else begin
       PredictionTargets[Group,PredictionCounts[Group]]:=Channel;
       if Channel in [2,5] then begin
        PredictionSources[Group,PredictionCounts[Group]]:=0;
       end else begin
        PredictionSources[Group,PredictionCounts[Group]]:=1;
       end;
       inc(PredictionCounts[Group]);
      end;
     end;
    end;
   end;
  end;
  for Group:=0 to 14 do begin
   PredictionGroups[Group]:=Reader.ReadBit;
  end;
  for Group:=0 to 14 do begin
   if PredictionGroups[Group] then begin
    for Coefficient:=0 to PredictionCounts[Group]-1 do begin
     PredictionSelect[Group,Coefficient]:=Reader.ReadBit;
    end;
   end;
  end;
  for Group:=0 to 14 do begin
   for Coefficient:=0 to PredictionCounts[Group]-1 do begin
    if PredictionSelect[Group,Coefficient] then begin
     PredictionValues[Group,Coefficient]:=PredictionCoefficients[Reader.Read(3)];
    end;
   end;
  end;
 end;

 // The side information: matrix attenuation of the joint stereo carriers, scfsi, every transmitted channel, the low
 // frequency channel and the multilingual channels; the CRC ends with it
 MatrixAttenuationPresent:=false;
 if fHeader.DematrixProcedure<>3 then begin
  MatrixAttenuationPresent:=Reader.ReadBit;
 end;
 FillChar(MatrixLeft,SizeOf(MatrixLeft),#0);
 FillChar(MatrixRight,SizeOf(MatrixRight),#0);
 if MatrixAttenuationPresent then begin
  for Granule:=0 to 1 do begin
   for Channel:=2 to 6 do begin
    for Group:=DematrixLength to GroupCount(BlockTypes[Granule,Channel])-1 do begin
     if Carrier[Granule,Channel,Group] then begin
      MatrixLeft[Granule,Channel,Group]:=Reader.Read(3);
      MatrixRight[Granule,Channel,Group]:=Reader.Read(3);
     end;
    end;
   end;
  end;
 end;
 FillChar(SCFSI,SizeOf(SCFSI),#0);
 for TC:=2 to 6 do begin
  for Band:=0 to 3 do begin
   if TCPresent[0,TC] and TCPresent[1,TC] then begin
    SCFSI[TC,Band]:=Reader.ReadBit;
   end;
  end;
 end;
 FillChar(Infos,SizeOf(Infos),#0);
 for Granule:=0 to 1 do begin
  for TC:=2 to 6 do begin
   if TCPresent[Granule,TC] then begin
    ReadGranuleInfo(Infos[Granule,TC],BlockTypes[Granule,TC]);
   end;
  end;
 end;
 LFELength:=0;
 LFEGain:=0;
 LFETable:=0;
 if fHeader.LFE then begin
  LFELength:=Reader.Read(8);
  LFEGain:=Reader.Read(8);
  LFETable:=Reader.Read(5);
 end;
 MultilingualHeader:=aBase;
 if fHeader.MultilingualHalfRate then begin
  MultilingualHeader.Bytes[1]:=MultilingualHeader.Bytes[1] and not $08;
 end;
 MultilingualGranules:=0;
 FillChar(MultilingualSCFSI,SizeOf(MultilingualSCFSI),#0);
 if (fHeader.MultilingualChannels>0) and fHeader.MultilingualLayer3 then begin
  ReadMultilingualSide;
 end;
 if Reader.Overrun then begin
  exit;
 end;
 CRC:=PasLLMAudioMPEGCRC($ffff,aData,aFirst,fHeader.Bits);
 CRC:=PasLLMAudioMPEGCRC(CRC,aData,CRCEnd,Reader.Position-CRCEnd);
 if CRC<>TransmittedCRC then begin
  exit;
 end;

 // The main data: what mc_data_begin reaches back into the reservoir, then this frame's own from the next whole byte
 // on, which the reservoir keeps for the frames after
 PayloadStart:=(Reader.Position+7) and not TPasLLMSizeInt(7);
 PayloadBytes:=Max(0,((aFirst+aBits)-PayloadStart) shr 3);
 PayloadBytes:=Min(PayloadBytes,SizeOf(fMainData)-PasLLMAudioMPEGMultichannel3ReservoirBytes);
 Back:=Min(MainDataBegin,fReservoirBytes);
 if Back>0 then begin
  Move(fReservoir[fReservoirBytes-Back],fMainData[0],Back);
 end;
 if PayloadBytes>0 then begin
  Move(aData^[PayloadStart shr 3],fMainData[Back],PayloadBytes);
 end;
 if PayloadBytes>=PasLLMAudioMPEGMultichannel3ReservoirBytes then begin
  Move(aData^[((PayloadStart shr 3)+PayloadBytes)-PasLLMAudioMPEGMultichannel3ReservoirBytes],fReservoir[0],PasLLMAudioMPEGMultichannel3ReservoirBytes);
  fReservoirBytes:=PasLLMAudioMPEGMultichannel3ReservoirBytes;
 end else begin
  if (fReservoirBytes+PayloadBytes)>PasLLMAudioMPEGMultichannel3ReservoirBytes then begin
   Move(fReservoir[(fReservoirBytes+PayloadBytes)-PasLLMAudioMPEGMultichannel3ReservoirBytes],fReservoir[0],
        PasLLMAudioMPEGMultichannel3ReservoirBytes-PayloadBytes);
   fReservoirBytes:=PasLLMAudioMPEGMultichannel3ReservoirBytes-PayloadBytes;
  end;
  if PayloadBytes>0 then begin
   Move(aData^[PayloadStart shr 3],fReservoir[fReservoirBytes],PayloadBytes);
  end;
  inc(fReservoirBytes,PayloadBytes);
 end;
 if Back<MainDataBegin then begin
  exit;
 end;
 MainReader.Initialize(@fMainData[0],Back+PayloadBytes);

 // The transmitted channels: their scalefactors and Huffman codes, of the bands present only, one after the other;
 // the regions of the codes count those bands. Spread out to their places and requantized
 FillChar(TCSpectra,SizeOf(TCSpectra),#0);
 FillChar(PackedPlaces,SizeOf(PackedPlaces),#0);
 for Granule:=0 to 1 do begin
  for TC:=2 to 6 do begin
   if TCPresent[Granule,TC] then begin
    Start:=MainReader.Position;

    // The packed partition: the band entries that are present, one after the other, with their widths and where they
    // lie in the spectrum. The channel is coded as a granule of MPEG-1 whose bands these are: slen1 and slen2, the
    // groups of scfsi, pretab and the regions of the Huffman codes count them
    Info:=Infos[Granule,TC];
    Count:=0;
    Line:=0;
    Entry:=0;
    while Infos[Granule,TC].Bands^[Entry]<>0 do begin
     if Info.BlockType=2 then begin
      Band:=Entry div 3;
     end else begin
      Band:=Entry;
     end;
     if DataPresent[Granule,TC,Min(Band,21)] then begin
      PackedWidths[Count]:=Infos[Granule,TC].Bands^[Entry];
      PackedPlaces[Count]:=Line;
      PackedBands[Count]:=Band;
      inc(Count);
     end;
     inc(Line,Infos[Granule,TC].Bands^[Entry]);
     inc(Entry);
    end;
    PackedWidths[Count]:=0;
    Info.Bands:=@PackedWidths[0];
    if Info.BlockType=2 then begin
     Info.LongBands:=0;
     Info.ShortBands:=Count;
    end else begin
     Info.LongBands:=Count;
     Info.ShortBands:=0;
    end;
    PackedLines:=0;
    Info.Region1Start:=0;
    Info.Region2Start:=0;
    for Entry:=0 to Count-1 do begin
     inc(PackedLines,PackedWidths[Entry]);
     if Entry<=Info.Region0Count then begin
      Info.Region1Start:=PackedLines;
     end;
     if Entry<=((Info.Region0Count+Info.Region1Count)+1) then begin
      Info.Region2Start:=PackedLines;
     end;
    end;
    if Info.BlockType<>0 then begin
     Info.Region2Start:=PasLLMAudioMPEGLayer3Lines;
    end;
    Info.Region2Start:=Max(Info.Region2Start,Info.Region1Start);

    // Scalefactors and Huffman codes of the packed bands, requantized there and then spread out to their places
    Reader:=MainReader;
    ReadTCScalefactors(Granule,TC,Count);
    MainReader:=Reader;
    Index:=PasLLMAudioMPEGLayer3ReadHuffman(MainReader,Info,Start+Info.Part23Length,Quantized);
    PasLLMAudioMPEGLayer3Requantize(Quantized,Min(Index,PackedLines),Info,fScalefactors[TC],PackedSpectrum);
    Index:=0;
    for Entry:=0 to Count-1 do begin
     for LineOffset:=0 to PackedWidths[Entry]-1 do begin
      if (PackedPlaces[Entry]+LineOffset)<PasLLMAudioMPEGLayer3Lines then begin
       TCSpectra[Granule,TC][PackedPlaces[Entry]+LineOffset]:=PackedSpectrum[Index];
      end;
      inc(Index);
     end;
    end;
   end;
  end;
 end;

 // The low frequency channel: pairs of the same line in both granules until its bits are used up, six lines at most,
 // requantized with its gain alone
 FillChar(LFEValues,SizeOf(LFEValues),#0);
 FillChar(Pair,SizeOf(Pair),#0);
 if fHeader.LFE then begin
  Start:=MainReader.Position;
  Gain:=Ldexp(Power(2.0,TPasLLMDouble((LFEGain-210) and 3)/4.0),PasLLMAudioShiftRight32(LFEGain-210,2));
  Line:=0;
  while (Line<6) and (MainReader.Position<(Start+LFELength)) do begin
   PasLLMAudioMPEGLayer3ReadPair(MainReader,LFETable,Pair[0],Pair[1]);
   for Granule:=0 to 1 do begin
    if Pair[Granule]<0 then begin
     LFEValues[Granule,Line]:=-(Power43[Min(-Pair[Granule],8206)]*Gain);
    end else begin
     LFEValues[Granule,Line]:=Power43[Min(Pair[Granule],8206)]*Gain;
    end;
   end;
   inc(Line);
  end;
  MainReader.Position:=Start+LFELength;
 end;

 // The multilingual channels: their main data as MPEG-1 (or MPEG-2 at half the sampling frequency) has it
 FillChar(fMultilingual,SizeOf(fMultilingual),#0);
 if MultilingualHeader.IsMPEG1 then begin
  fMultilingualSlots:=36;
 end else begin
  fMultilingualSlots:=18;
 end;
 if (fHeader.MultilingualChannels>0) and fHeader.MultilingualLayer3 then begin
  for Granule:=0 to MultilingualGranules-1 do begin
   for MultilingualChannel:=0 to fHeader.MultilingualChannels-1 do begin
    Info:=MultilingualInfos[Granule,MultilingualChannel];
    Start:=MainReader.Position;
    if Granule=1 then begin
     PasLLMAudioMPEGLayer3ReadScalefactors(MultilingualHeader,MainReader,Info,MultilingualSCFSI[MultilingualChannel],
                                           false,fMultilingualScalefactors[MultilingualChannel]);
    end else begin
     PasLLMAudioMPEGLayer3ReadScalefactors(MultilingualHeader,MainReader,Info,0,false,fMultilingualScalefactors[MultilingualChannel]);
    end;
    Count:=PasLLMAudioMPEGLayer3ReadHuffman(MainReader,Info,Start+Info.Part23Length,Quantized);
    PasLLMAudioMPEGLayer3Requantize(Quantized,Count,Info,fMultilingualScalefactors[MultilingualChannel],Spectra[2]);
    PasLLMAudioMPEGLayer3Hybrid(@Spectra[2],Info,@fMultilingualOverlap[MultilingualChannel],@fMultilingual[MultilingualChannel],Granule*18);
   end;
  end;
 end;

 // The downmix of the dematrix procedure: Lo = alpha*(L + beta*C + gamma*LS), Ro = alpha*(R + beta*C + gamma*RS),
 // the mono surround in both; with procedure 2 the surround as jS, the mean of both, taken from Lo and added to Ro
 case fHeader.DematrixProcedure of
  1:begin
   Alpha:=1.0/(1.5+(0.5*SquareRoot2));
   Beta:=OneOverSquareRoot2;
   Gamma:=0.5;
  end;
  else begin
   Alpha:=1.0/(1.0+SquareRoot2);
   Beta:=OneOverSquareRoot2;
   Gamma:=OneOverSquareRoot2;
  end;
 end;
 FillChar(Weights,SizeOf(Weights),#0);
 Weights[0,2]:=1.0;
 Weights[1,3]:=1.0;
 if fHeader.Center<>0 then begin
  Weights[0,4]:=Beta;
  Weights[1,4]:=Beta;
 end;
 if fHeader.Surround=1 then begin
  if fHeader.DematrixProcedure=2 then begin
   Weights[0,5]:=-Gamma;
  end else begin
   Weights[0,5]:=Gamma;
  end;
  Weights[1,5]:=Gamma;
 end else if fHeader.Surround=2 then begin
  if fHeader.DematrixProcedure=2 then begin
   Weights[0,5]:=-0.5*Gamma;
   Weights[0,6]:=-0.5*Gamma;
   Weights[1,5]:=0.5*Gamma;
   Weights[1,6]:=0.5*Gamma;
  end else begin
   Weights[0,5]:=Gamma;
   Weights[1,6]:=Gamma;
  end;
 end;

 // Granule by granule: every channel of the presentation group by group out of its source, the dematrixed ones out of
 // Lo and Ro, then through the hybrid filterbank
 FillChar(fOutputs,SizeOf(fOutputs),#0);
 FillChar(UnknownChannels,SizeOf(UnknownChannels),#0);
 for Granule:=0 to 1 do begin
  FillChar(Spectra,SizeOf(Spectra),#0);
  for Channel:=2 to 6 do begin
   Known[Channel]:=true;
  end;

  // The transmitted groups, the scaled ones, Lo and Ro where a list names them; prediction on top
  for Channel:=2 to 6 do begin
   if ChannelPresent(Channel) then begin
    FillChar(Info,SizeOf(Info),#0);
    Info.BlockType:=BlockTypes[Granule,Channel];
    Info.SetLayout(aBase);
    Groups:=GroupCount(Info.BlockType);
    for Group:=0 to Groups-1 do begin
     GroupLines(Info,Group,First,Last);
     Source:=Sources[Granule,Channel,Group];
     case Source of
      -1:begin
      end;
      7:begin
       Known[Channel]:=false;
      end;
      else begin
       Factor:=1.0;
       if Source<>Channel then begin

        // A scaled copy: steps of 1/sqrt(2) or 1/sqrt(sqrt(2)), from 3/4 of the range on upwards
        if AttenuationScales[Granule,Channel]=1 then begin
         Base:=OneOverSquareRoot2;
        end else begin
         Base:=Power(2.0,-QuarterStep);
        end;
        Value:=Attenuations[Granule,Channel,Group];
        Range:=1 shl (AttenuationRanges[Granule,Channel]+2);
        if (Value*4)<(Range*3) then begin
         Factor:=Power(Base,TPasLLMDouble(Value));
        end else begin
         Factor:=Power(Base,TPasLLMDouble(Value-Range));
        end;

       end;
       for Line:=First to Last-1 do begin
        case Source of
         0,1:begin
          Spectra[Channel][Line]:=aLayer3.Spectra[Granule,Source]^[Line]*Factor;
         end;
         else begin
          Spectra[Channel][Line]:=TCSpectra[Granule,Source][Line]*Factor;
         end;
        end;
       end;
      end;
     end;
     if PredictionOn and PredictionGroups[Group] then begin
      for Coefficient:=0 to PredictionCounts[Group]-1 do begin
       if ((PredictionTargets[Group,Coefficient]=Channel) and PredictionSelect[Group,Coefficient]) and (Source>=2) then begin
        for Line:=First to Last-1 do begin
         Spectra[Channel][Line]:=Spectra[Channel][Line]+
                                 (PredictionValues[Group,Coefficient]*aLayer3.Spectra[Granule,PredictionSources[Group,Coefficient]]^[Line]);
        end;
       end;
      end;
     end;
    end;
   end;
  end;

  // Dematrixing, group by group of the left channel's layout: the downmix solved for the one or two channels it is
  // to give, one equation with one of them first; a phantom center that comes out of it keeps only its lower lines,
  // before the other channel is taken from it
  if (fHeader.DematrixProcedure<>3) and not fHeader.SecondStereo then begin
   FillChar(Info,SizeOf(Info),#0);
   Info.BlockType:=BlockTypes[Granule,2];
   Info.SetLayout(aBase);
   Groups:=GroupCount(Info.BlockType);
   for Group:=0 to Groups-1 do begin
    Unknown:=0;
    for Channel:=2 to 6 do begin
     if (ChannelPresent(Channel) and (Sources[Granule,Channel,Group]=7)) and (Unknown<2) then begin
      UnknownChannels[Unknown]:=Channel;
      inc(Unknown);
     end;
    end;
    if Unknown=0 then begin
     continue;
    end;
    GroupLines(Info,Group,First,Last);
    for Line:=First to Last-1 do begin
     LeftSide:=aLayer3.Spectra[Granule,0]^[Line]/Alpha;
     RightSide:=aLayer3.Spectra[Granule,1]^[Line]/Alpha;
     for Channel:=2 to 6 do begin
      if ChannelPresent(Channel) and (Sources[Granule,Channel,Group]<>7) then begin
       if (MatrixAttenuationPresent and (Sources[Granule,Channel,Group]>=2)) and (Sources[Granule,Channel,Group]<>Channel) then begin
        TC:=Sources[Granule,Channel,Group];
        LeftSide:=LeftSide-((Weights[0,Channel]*Power(2.0,-(QuarterStep*MatrixLeft[Granule,TC,Group])))*Spectra[Channel][Line]);
        RightSide:=RightSide-((Weights[1,Channel]*Power(2.0,-(QuarterStep*MatrixRight[Granule,TC,Group])))*Spectra[Channel][Line]);
       end else begin
        LeftSide:=LeftSide-(Weights[0,Channel]*Spectra[Channel][Line]);
        RightSide:=RightSide-(Weights[1,Channel]*Spectra[Channel][Line]);
       end;
      end;
     end;
     if Unknown=1 then begin
      Channel:=UnknownChannels[0];
      if Weights[0,Channel]<>0.0 then begin
       Solution:=LeftSide/Weights[0,Channel];
      end else begin
       Solution:=RightSide/Weights[1,Channel];
      end;
      if ((Channel=4) and (fHeader.Center=3)) and (Line>=PhantomLines[aBase.SampleRateIndex]) then begin
       Solution:=0.0;
      end;
      Spectra[Channel][Line]:=Solution;
     end else begin

      // Two of them: where an equation has only one, that one first and the other out of the other equation; else
      // both at once, and with a limited phantom center the other once more out of it
      Coefficients[0,0]:=Weights[0,UnknownChannels[0]];
      Coefficients[0,1]:=Weights[0,UnknownChannels[1]];
      Coefficients[1,0]:=Weights[1,UnknownChannels[0]];
      Coefficients[1,1]:=Weights[1,UnknownChannels[1]];
      Sides[0]:=LeftSide;
      Sides[1]:=RightSide;
      Equation:=-1;
      for Row:=0 to 1 do begin
       if (Equation<0) and ((Coefficients[Row,0]=0.0)<>(Coefficients[Row,1]=0.0)) then begin
        Equation:=Row;
       end;
      end;
      if Equation>=0 then begin
       if Coefficients[Equation,0]<>0.0 then begin
        First:=0;
       end else begin
        First:=1;
       end;
       Values[First]:=Sides[Equation]/Coefficients[Equation,First];
       if ((UnknownChannels[First]=4) and (fHeader.Center=3)) and (Line>=PhantomLines[aBase.SampleRateIndex]) then begin
        Values[First]:=0.0;
       end;
       if Coefficients[1-Equation,1-First]<>0.0 then begin
        Values[1-First]:=(Sides[1-Equation]-(Coefficients[1-Equation,First]*Values[First]))/Coefficients[1-Equation,1-First];
       end else begin
        Values[1-First]:=0.0;
       end;
      end else begin
       Determinant:=(Coefficients[0,0]*Coefficients[1,1])-(Coefficients[0,1]*Coefficients[1,0]);
       if abs(Determinant)>DeterminantEpsilon then begin
        Values[0]:=((Sides[0]*Coefficients[1,1])-(Coefficients[0,1]*Sides[1]))/Determinant;
        Values[1]:=((Coefficients[0,0]*Sides[1])-(Sides[0]*Coefficients[1,0]))/Determinant;
       end else begin
        Values[0]:=0.5*((Sides[0]/(Coefficients[0,0]+Coefficients[0,1]))+(Sides[1]/(Coefficients[1,0]+Coefficients[1,1])));
        Values[1]:=Values[0];
       end;
       for First:=0 to 1 do begin
        if ((UnknownChannels[First]=4) and (fHeader.Center=3)) and (Line>=PhantomLines[aBase.SampleRateIndex]) then begin
         Values[First]:=0.0;
         if Coefficients[0,1-First]<>0.0 then begin
          Values[1-First]:=(Sides[0]-(Coefficients[0,First]*Values[First]))/Coefficients[0,1-First];
         end else if Coefficients[1,1-First]<>0.0 then begin
          Values[1-First]:=(Sides[1]-(Coefficients[1,First]*Values[First]))/Coefficients[1,1-First];
         end;
        end;
       end;
      end;
      Spectra[UnknownChannels[0]][Line]:=Values[0];
      Spectra[UnknownChannels[1]][Line]:=Values[1];

     end;
    end;
   end;
  end;

  // Through the hybrid filterbank with each channel's block type
  for Channel:=2 to 6 do begin
   if ChannelPresent(Channel) then begin
    case Channel of
     2:begin
      Output:=TPasLLMAudioMPEGMultichannelOutput.Left;
     end;
     3:begin
      Output:=TPasLLMAudioMPEGMultichannelOutput.Right;
     end;
     4:begin
      Output:=TPasLLMAudioMPEGMultichannelOutput.Center;
     end;
     5:begin
      if fHeader.SecondStereo then begin
       Output:=TPasLLMAudioMPEGMultichannelOutput.Left2;
      end else begin
       Output:=TPasLLMAudioMPEGMultichannelOutput.LeftSurround;
      end;
     end;
     else begin
      if fHeader.SecondStereo then begin
       Output:=TPasLLMAudioMPEGMultichannelOutput.Right2;
      end else begin
       Output:=TPasLLMAudioMPEGMultichannelOutput.RightSurround;
      end;
     end;
    end;
    FillChar(Info,SizeOf(Info),#0);
    Info.BlockType:=BlockTypes[Granule,Channel];
    Info.SetLayout(aBase);
    PasLLMAudioMPEGLayer3Hybrid(@Spectra[Channel],Info,@fOverlap[Output],@fOutputs[Output],Granule*18);
   end;
  end;

  // The low frequency channel: the inverse MDCT of a short block of its six lines, as a DCT-IV of 6 points unfolded,
  // windowed, its first half added to what the granule before left
  if fHeader.LFE then begin
   for Term:=0 to 5 do begin
    Sum:=0.0;
    for Sample:=0 to 5 do begin
     Sum:=Sum+(LFEValues[Granule,Sample]*DCTIV6[Term,Sample]);
    end;
    LFETransformed[Term]:=Sum;
   end;
   for Sample:=0 to 2 do begin
    LFEWindowed[Sample]:=LFETransformed[Sample+3]*WindowShort[Sample];
   end;
   for Sample:=3 to 8 do begin
    LFEWindowed[Sample]:=-(LFETransformed[8-Sample]*WindowShort[Sample]);
   end;
   for Sample:=9 to 11 do begin
    LFEWindowed[Sample]:=-(LFETransformed[Sample-9]*WindowShort[Sample]);
   end;
   for Sample:=0 to 5 do begin
    fLFE[(Granule*6)+Sample]:=LFEWindowed[Sample]+fLFEOverlap[Sample];
    fLFEOverlap[Sample]:=LFEWindowed[6+Sample];
   end;
  end;

 end;

 fSoundHeader:=fHeader;
 result:=true;
end;

procedure InitializeTables;
var Index,Other:TPasLLMInt32;
begin
 for Index:=0 to 5 do begin
  for Other:=0 to 5 do begin
   DCTIV6[Index,Other]:=cos(((pi/24.0)*((2*Index)+1))*((2*Other)+1));
  end;
 end;
 for Index:=0 to 11 do begin
  WindowShort[Index]:=sin((pi/12.0)*(Index+0.5));
 end;
 for Index:=0 to length(Power43)-1 do begin
  Power43[Index]:=Power(TPasLLMDouble(Index),FourThirds);
 end;
end;

initialization
 InitializeTables;
end.
