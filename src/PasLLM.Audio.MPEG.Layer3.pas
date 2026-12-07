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
unit PasLLM.Audio.MPEG.Layer3;
{$i PasLLM.inc}
{$ifdef fpc}
 {$if FPC_FULLVERSION>=30301}
  {$excessprecision off}
 {$ifend}
{$endif}

// Layer III of MPEG audio (11172-3, 2.4.1.7, 2.4.2.7 and 2.4.3.4; the lower sampling frequencies of 13818-3, 2.4;
// MPEG-2.5): side information, the bit reservoir, scalefactors, Huffman codes, requantization, mid/side and intensity
// stereo, and the hybrid filterbank of alias reduction, inverse MDCT, overlap and frequency inversion, which leaves
// subband samples for the polyphase filterbank.
//
// The spectrum of a granule stays in the order of its coding - bands, and in short blocks within a band its three
// windows one after the other - until the hybrid filterbank reorders it. The multichannel extension reads it there,
// and builds its channels out of these spectra before they go through the same filterbank.

interface

uses SysUtils,
     Math,
     PasLLM.Types,
     PasLLM.Audio,
     PasLLM.Audio.MPEG.Tables,
     PasLLM.Audio.MPEG.Common;

const PasLLMAudioMPEGLayer3Lines=576;

      // The most entries of a band layout (long and short bands, the latter three to a band)
      PasLLMAudioMPEGLayer3MaximumBands=40;

      // How much of the main data is kept for the frames after: more than any main_data_begin reaches back
      PasLLMAudioMPEGLayer3ReservoirBytes=4096;

type TPasLLMAudioMPEGLayer3Spectrum=array[0..PasLLMAudioMPEGLayer3Lines-1] of TPasLLMDouble;
     PPasLLMAudioMPEGLayer3Spectrum=^TPasLLMAudioMPEGLayer3Spectrum;

     TPasLLMAudioMPEGLayer3Quantized=array[0..PasLLMAudioMPEGLayer3Lines-1] of TPasLLMInt32;
     PPasLLMAudioMPEGLayer3Quantized=^TPasLLMAudioMPEGLayer3Quantized;

     // The second halves of the last inverse transforms of a channel, which the next granule adds
     TPasLLMAudioMPEGLayer3Overlap=array[0..PasLLMAudioMPEGSubbands-1,0..17] of TPasLLMDouble;
     PPasLLMAudioMPEGLayer3Overlap=^TPasLLMAudioMPEGLayer3Overlap;

     { TPasLLMAudioMPEGLayer3GranuleInfo }

     // The side information of one granule of one channel
     TPasLLMAudioMPEGLayer3GranuleInfo=record
      public
       Part23Length:TPasLLMInt32;
       BigValues:TPasLLMInt32;
       GlobalGain:TPasLLMInt32;
       ScalefacCompress:TPasLLMInt32;
       // 0 normal, 1 start, 2 short, 3 stop
       BlockType:TPasLLMInt32;
       MixedBlock:boolean;
       TableSelect:array[0..2] of TPasLLMInt32;
       SubblockGain:array[0..2] of TPasLLMInt32;
       Region0Count:TPasLLMInt32;
       Region1Count:TPasLLMInt32;
       Preflag:boolean;
       ScalefacScale:TPasLLMInt32;
       Count1Table:TPasLLMInt32;
       // The bands in the order of the coding: their widths in lines (a row ending with 0), how many of them are
       // long, how many short (three to a band), and how many subbands at the bottom are transformed as long blocks
       Bands:PPasLLMUInt8Array;
       LongBands:TPasLLMInt32;
       ShortBands:TPasLLMInt32;
       LongSubbands:TPasLLMInt32;
       // How many subbands at the bottom take the normal window: the lowest two of a mixed block (four at 8 kHz, whose
       // bands are twice as wide), whatever its block type
       NormalWindowSubbands:TPasLLMInt32;
       // Where region 1 and region 2 of the Huffman coding begin, in lines
       Region1Start:TPasLLMInt32;
       Region2Start:TPasLLMInt32;
       procedure SetLayout(const aHeader:TPasLLMAudioMPEGHeader);
     end;
     PPasLLMAudioMPEGLayer3GranuleInfo=^TPasLLMAudioMPEGLayer3GranuleInfo;

     { TPasLLMAudioMPEGLayer3SideInfo }

     TPasLLMAudioMPEGLayer3SideInfo=record
      public
       MainDataBegin:TPasLLMInt32;
       Granules:TPasLLMInt32;
       Channels:TPasLLMInt32;
       // MPEG-1: which of the four groups of bands granule 1 takes over from granule 0, group 0 in bit 3
       SCFSI:array[0..1] of TPasLLMInt32;
       Info:array[0..1,0..1] of TPasLLMAudioMPEGLayer3GranuleInfo;
     end;
     PPasLLMAudioMPEGLayer3SideInfo=^TPasLLMAudioMPEGLayer3SideInfo;

     { TPasLLMAudioMPEGLayer3Scalefactors }

     // The scalefactors of a granule and channel per band entry, and as intensity positions, -1 where the position is
     // illegal
     TPasLLMAudioMPEGLayer3Scalefactors=record
      public
       Values:array[0..PasLLMAudioMPEGLayer3MaximumBands-1] of TPasLLMInt32;
       Positions:array[0..PasLLMAudioMPEGLayer3MaximumBands-1] of TPasLLMInt32;
     end;
     PPasLLMAudioMPEGLayer3Scalefactors=^TPasLLMAudioMPEGLayer3Scalefactors;

     { TPasLLMAudioMPEGLayer3Decoder }

     // The Layer III part of a frame: its side information and its main data out of the bit reservoir, decoded into
     // the spectra of its granules, which Synthesize turns into subband samples
     TPasLLMAudioMPEGLayer3Decoder=class
      private
       fReservoir:array[0..PasLLMAudioMPEGLayer3ReservoirBytes-1] of TPasLLMUInt8;
       fReservoirBytes:TPasLLMInt32;
       fMainData:TPasLLMUInt8DynamicArray;
       fMainDataBytes:TPasLLMInt32;
       fAudioEnd:TPasLLMSizeInt;
       fSide:TPasLLMAudioMPEGLayer3SideInfo;
       fScalefactors:array[0..1] of TPasLLMAudioMPEGLayer3Scalefactors;
       fSpectra:array[0..1,0..1] of TPasLLMAudioMPEGLayer3Spectrum;
       fOverlap:array[0..1] of TPasLLMAudioMPEGLayer3Overlap;
       fDecoded:boolean;
       function GetSpectrum(const aGranule,aChannel:TPasLLMInt32):PPasLLMAudioMPEGLayer3Spectrum;
       function GetInfo(const aGranule,aChannel:TPasLLMInt32):PPasLLMAudioMPEGLayer3GranuleInfo;
       function GetMainData:PPasLLMUInt8Array;
      public
       constructor Create; reintroduce;
       destructor Destroy; override;
       // Forgets the reservoir and the overlap: after a jump, or where a stream begins anew
       procedure Reset;
       // The frame behind aReader (behind the header and the CRC, up to the end of the frame): its side information
       // read, its main data taken into the reservoir, its granules decoded. False where the side information is not
       // valid. Where the reservoir does not reach back far enough (the first frames after a jump), or where aDamaged
       // says the CRC failed, the spectra are silent and Decoded is false; the main data goes into the reservoir all
       // the same
       function Decode(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;const aDamaged:boolean):boolean;
       // The spectra of channel aChannel through the hybrid filterbank, 18 slots a granule
       procedure Synthesize(const aChannel:TPasLLMInt32;const aSlots:PPasLLMAudioMPEGSubbandSlots);
      public
       property Side:TPasLLMAudioMPEGLayer3SideInfo read fSide;
       property Spectra[const aGranule,aChannel:TPasLLMInt32]:PPasLLMAudioMPEGLayer3Spectrum read GetSpectrum;
       property Info[const aGranule,aChannel:TPasLLMInt32]:PPasLLMAudioMPEGLayer3GranuleInfo read GetInfo;
       property Decoded:boolean read fDecoded;
       // The main data of the frame as it was read: from main_data_begin on, and the bit after its audio data, where
       // the multichannel extension and the ancillary data follow
       property MainData:PPasLLMUInt8Array read GetMainData;
       property MainDataBytes:TPasLLMInt32 read fMainDataBytes;
       property AudioEnd:TPasLLMSizeInt read fAudioEnd;
     end;

// The bytes of the side information of a frame: 17 or 32 in MPEG-1, 9 or 17 in MPEG-2 and 2.5, for one channel or
// two. It is what the CRC covers after the header
function PasLLMAudioMPEGLayer3SideInfoBytes(const aHeader:TPasLLMAudioMPEGHeader):TPasLLMInt32;

// The side information of a frame (11172-3, 2.4.1.7; 13818-3, 2.4.1.7). False where it cannot be: big values beyond
// 288 lines, or window switching with block type 0
function PasLLMAudioMPEGLayer3ReadSideInfo(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                           out aSide:TPasLLMAudioMPEGLayer3SideInfo):boolean;

// The scalefactors of one granule and channel. aSCFSI are the groups of bands MPEG-1 takes over from granule 0, whose
// values aScalefactors still hold; aIntensityChannel is the right channel of an intensity coded frame, whose
// scalefactors MPEG-2 codes otherwise. Sets the preflag of MPEG-2 in aInfo
procedure PasLLMAudioMPEGLayer3ReadScalefactors(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                                var aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;const aSCFSI:TPasLLMInt32;
                                                const aIntensityChannel:boolean;var aScalefactors:TPasLLMAudioMPEGLayer3Scalefactors);

// The Huffman coded values of a granule up to bit aEnd (11172-3, 2.4.2.7, Huffmancodebits): how many lines were
// decoded; the reader stands at aEnd afterwards
function PasLLMAudioMPEGLayer3ReadHuffman(var aReader:TPasLLMAudioMPEGBitReader;const aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                          const aEnd:TPasLLMSizeInt;out aQuantized:TPasLLMAudioMPEGLayer3Quantized):TPasLLMInt32;

// One pair of Huffman coded values with table aTable, its linbits and signs (as the multichannel extension codes its
// low frequency channel)
procedure PasLLMAudioMPEGLayer3ReadPair(var aReader:TPasLLMAudioMPEGBitReader;const aTable:TPasLLMInt32;out aX,aY:TPasLLMInt32);

// The decoded values requantized and scaled (11172-3, 2.4.3.4): sign(q)*|q|^(4/3)*2^(gain/4)
procedure PasLLMAudioMPEGLayer3Requantize(const aQuantized:TPasLLMAudioMPEGLayer3Quantized;const aCount:TPasLLMInt32;
                                          const aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                          const aScalefactors:TPasLLMAudioMPEGLayer3Scalefactors;
                                          out aSpectrum:TPasLLMAudioMPEGLayer3Spectrum);

// Mid/side and intensity stereo of a granule, on the spectra of both channels
procedure PasLLMAudioMPEGLayer3Stereo(const aHeader:TPasLLMAudioMPEGHeader;const aRightInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                      const aRightScalefactors:TPasLLMAudioMPEGLayer3Scalefactors;
                                      const aLeft,aRight:PPasLLMAudioMPEGLayer3Spectrum);

// The hybrid filterbank: aSpectrum (which it changes) reordered, alias reduced and transformed, with aOverlap of the
// channel, into 18 slots from aFirstSlot on
procedure PasLLMAudioMPEGLayer3Hybrid(const aSpectrum:PPasLLMAudioMPEGLayer3Spectrum;const aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                      const aOverlap:PPasLLMAudioMPEGLayer3Overlap;const aSlots:PPasLLMAudioMPEGSubbandSlots;
                                      const aFirstSlot:TPasLLMInt32);

implementation

type TPasLLMAudioMPEGLayer3PartitionCounts=array[boolean,0..2,0..2,0..3] of TPasLLMUInt8;

     TPasLLMAudioMPEGLayer3AliasValues=array[0..7] of TPasLLMDouble;

     TPasLLMAudioMPEGLayer3Power43=array[0..8206] of TPasLLMDouble;

     TPasLLMAudioMPEGLayer3QuarterPowers=array[0..3] of TPasLLMDouble;

     TPasLLMAudioMPEGLayer3Transform18=array[0..17,0..17] of TPasLLMDouble;

     TPasLLMAudioMPEGLayer3Transform6=array[0..5,0..5] of TPasLLMDouble;

     TPasLLMAudioMPEGLayer3LongWindows=array[0..3,0..35] of TPasLLMDouble;

     TPasLLMAudioMPEGLayer3ShortWindow=array[0..11] of TPasLLMDouble;

     TPasLLMAudioMPEGLayer3IntensityRatios=array[0..6,0..1] of TPasLLMDouble;

const // MPEG-2: how many scalefactors each of the four partitions holds (13818-3, 2.4.3.2), by the range of
      // scalefac_compress and by long, short and mixed blocks; for the ordinary channels and for the right channel of
      // intensity stereo
      PartitionCounts:TPasLLMAudioMPEGLayer3PartitionCounts=
       (
        (
         ((6,5,5,5),(9,9,9,9),(6,9,9,9)),
         ((6,5,7,3),(9,9,12,6),(6,9,12,6)),
         ((11,10,0,0),(18,18,0,0),(15,18,0,0))
        ),
        (
         ((7,7,7,0),(12,12,12,0),(6,15,12,0)),
         ((6,6,6,3),(12,9,9,6),(6,12,9,6)),
         ((8,8,5,0),(15,12,9,0),(6,18,9,0))
        )
       );

      // The alias reduction (11172-3, table B.9): c[i]
      AliasCoefficients:TPasLLMAudioMPEGLayer3AliasValues=(-0.6,-0.535,-0.33,-0.185,-0.095,-0.041,-0.0142,-0.0037);

      OneOverSquareRoot2:TPasLLMDouble=0.70710678118654752440;

      // A quarter of the step of a power of two, for the intensity scale of MPEG-2
      QuarterStep:TPasLLMDouble=0.25;

      // As a decimal: the quotient 4.0/3.0 of two constants Single holds exactly is folded in Single precision
      FourThirds:TPasLLMDouble=1.3333333333333333333;

var Power43:TPasLLMAudioMPEGLayer3Power43;
    QuarterPowers:TPasLLMAudioMPEGLayer3QuarterPowers;
    AliasCS:TPasLLMAudioMPEGLayer3AliasValues;
    AliasCA:TPasLLMAudioMPEGLayer3AliasValues;
    DCTIV18:TPasLLMAudioMPEGLayer3Transform18;
    DCTIV6:TPasLLMAudioMPEGLayer3Transform6;
    WindowsLong:TPasLLMAudioMPEGLayer3LongWindows;
    WindowShort:TPasLLMAudioMPEGLayer3ShortWindow;
    IntensityRatios:TPasLLMAudioMPEGLayer3IntensityRatios;

{ TPasLLMAudioMPEGLayer3GranuleInfo }

procedure TPasLLMAudioMPEGLayer3GranuleInfo.SetLayout(const aHeader:TPasLLMAudioMPEGHeader);
var Row,Index,Count:TPasLLMInt32;
begin

 // The row of the sampling frequency: 11.025 and 12 kHz share theirs
 Row:=aHeader.SampleRateNumber;
 if Row<>0 then begin
  dec(Row);
 end;

 // The subbands of the normal window
 if MixedBlock then begin
  if aHeader.SampleRateNumber=2 then begin
   NormalWindowSubbands:=4;
  end else begin
   NormalWindowSubbands:=2;
  end;
 end else begin
  NormalWindowSubbands:=0;
 end;

 // The bands
 if BlockType=2 then begin
  if MixedBlock then begin
   Bands:=@PasLLMAudioMPEGLayer3BandsMixed[Row,0];
   if aHeader.IsMPEG1 then begin
    LongBands:=8;
   end else begin
    LongBands:=6;
   end;
   ShortBands:=30;
   LongSubbands:=NormalWindowSubbands;
  end else begin
   Bands:=@PasLLMAudioMPEGLayer3BandsShort[Row,0];
   LongBands:=0;
   ShortBands:=39;
   LongSubbands:=0;
  end;
 end else begin
  Bands:=@PasLLMAudioMPEGLayer3BandsLong[Row,0];
  LongBands:=22;
  ShortBands:=0;
  LongSubbands:=32;
 end;

 // The regions of the Huffman coding: in short blocks region 1 begins at line 36 (three short bands of the lower
 // sampling frequencies alike; at 8 kHz, whose bands are twice as wide, after the bands the count names), and there
 // is no region 2; else both follow the band counts
 if BlockType=2 then begin
  if aHeader.SampleRateNumber=2 then begin
   Region1Start:=0;
   for Index:=0 to Region0Count do begin
    inc(Region1Start,Bands^[Index]);
   end;
  end else begin
   Region1Start:=36;
  end;
  Region2Start:=PasLLMAudioMPEGLayer3Lines;
 end else begin
  Region1Start:=0;
  Region2Start:=0;
  Count:=0;
  Index:=0;
  while (Bands^[Index]<>0) and (Count<=((Region0Count+Region1Count)+1)) do begin
   if Count<=Region0Count then begin
    inc(Region1Start,Bands^[Index]);
   end;
   inc(Region2Start,Bands^[Index]);
   inc(Count);
   inc(Index);
  end;
  if BlockType<>0 then begin
   Region2Start:=PasLLMAudioMPEGLayer3Lines;
  end;
 end;
 Region1Start:=Min(Region1Start,PasLLMAudioMPEGLayer3Lines);
 Region2Start:=Min(Max(Region2Start,Region1Start),PasLLMAudioMPEGLayer3Lines);

end;

function PasLLMAudioMPEGLayer3SideInfoBytes(const aHeader:TPasLLMAudioMPEGHeader):TPasLLMInt32;
begin
 if aHeader.IsMPEG1 then begin
  if aHeader.Channels=1 then begin
   result:=17;
  end else begin
   result:=32;
  end;
 end else begin
  if aHeader.Channels=1 then begin
   result:=9;
  end else begin
   result:=17;
  end;
 end;
end;

function PasLLMAudioMPEGLayer3ReadSideInfo(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                           out aSide:TPasLLMAudioMPEGLayer3SideInfo):boolean;
var Granule,Channel:TPasLLMInt32;
    Info:PPasLLMAudioMPEGLayer3GranuleInfo;
begin
 result:=false;
 FillChar(aSide,SizeOf(aSide),#0);
 aSide.Channels:=aHeader.Channels;

 // main_data_begin, the private bits, and in MPEG-1 the scfsi
 if aHeader.IsMPEG1 then begin
  aSide.Granules:=2;
  aSide.MainDataBegin:=aReader.Read(9);
  if aSide.Channels=1 then begin
   aReader.Skip(5);
  end else begin
   aReader.Skip(3);
  end;
  for Channel:=0 to aSide.Channels-1 do begin
   aSide.SCFSI[Channel]:=aReader.Read(4);
  end;
 end else begin
  aSide.Granules:=1;
  aSide.MainDataBegin:=aReader.Read(8);
  if aSide.Channels=1 then begin
   aReader.Skip(1);
  end else begin
   aReader.Skip(2);
  end;
 end;

 // Every granule and channel
 for Granule:=0 to aSide.Granules-1 do begin
  for Channel:=0 to aSide.Channels-1 do begin
   Info:=@aSide.Info[Granule,Channel];
   Info^.Part23Length:=aReader.Read(12);
   Info^.BigValues:=aReader.Read(9);
   if Info^.BigValues>288 then begin
    exit;
   end;
   Info^.GlobalGain:=aReader.Read(8);
   if aHeader.IsMPEG1 then begin
    Info^.ScalefacCompress:=aReader.Read(4);
   end else begin
    Info^.ScalefacCompress:=aReader.Read(9);
   end;
   if aReader.ReadBit then begin

    // Window switching: a block type other than normal, two tables, the gains of the three windows; the regions
    // follow from the block type
    Info^.BlockType:=aReader.Read(2);
    if Info^.BlockType=0 then begin
     exit;
    end;
    Info^.MixedBlock:=aReader.ReadBit;
    Info^.TableSelect[0]:=aReader.Read(5);
    Info^.TableSelect[1]:=aReader.Read(5);
    Info^.TableSelect[2]:=0;
    Info^.SubblockGain[0]:=aReader.Read(3);
    Info^.SubblockGain[1]:=aReader.Read(3);
    Info^.SubblockGain[2]:=aReader.Read(3);
    if (Info^.BlockType=2) and not Info^.MixedBlock then begin
     Info^.Region0Count:=8;
    end else begin
     Info^.Region0Count:=7;
    end;
    Info^.Region1Count:=36;

   end else begin

    // Normal blocks: three tables and the two region counts
    Info^.BlockType:=0;
    Info^.MixedBlock:=false;
    Info^.TableSelect[0]:=aReader.Read(5);
    Info^.TableSelect[1]:=aReader.Read(5);
    Info^.TableSelect[2]:=aReader.Read(5);
    Info^.SubblockGain[0]:=0;
    Info^.SubblockGain[1]:=0;
    Info^.SubblockGain[2]:=0;
    Info^.Region0Count:=aReader.Read(4);
    Info^.Region1Count:=aReader.Read(3);

   end;
   if aHeader.IsMPEG1 then begin
    Info^.Preflag:=aReader.ReadBit;
   end else begin
    Info^.Preflag:=false;
   end;
   Info^.ScalefacScale:=aReader.Read(1);
   Info^.Count1Table:=aReader.Read(1);
   Info^.SetLayout(aHeader);
  end;
 end;

 result:=not aReader.Overrun;
end;

procedure PasLLMAudioMPEGLayer3ReadScalefactors(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;
                                                var aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;const aSCFSI:TPasLLMInt32;
                                                const aIntensityChannel:boolean;var aScalefactors:TPasLLMAudioMPEGLayer3Scalefactors);
const GroupFirst:array[0..3] of TPasLLMInt32=(0,6,11,16);
      GroupLast:array[0..3] of TPasLLMInt32=(5,10,15,20);
var Slen1,Slen2,Group,Index,Entry,Partition,Kind,Range,Compress:TPasLLMInt32;
    Slen:array[0..3] of TPasLLMInt32;
    Counts:PPasLLMUInt8Array;
    Value:TPasLLMInt32;

 // One value of aBits bits into entry Entry, its intensity position illegal at aIllegal
 procedure Take(const aBits,aIllegal:TPasLLMInt32);
 begin
  if aBits>0 then begin
   Value:=aReader.Read(aBits);
  end else begin
   Value:=0;
  end;
  aScalefactors.Values[Entry]:=Value;
  if (aBits>0) and (Value=aIllegal) then begin
   aScalefactors.Positions[Entry]:=-1;
  end else begin
   aScalefactors.Positions[Entry]:=Value;
  end;
  inc(Entry);
 end;

begin
 if aHeader.IsMPEG1 then begin

  // MPEG-1: slen1 and slen2 out of scalefac_compress; intensity position 7 is illegal
  Slen1:=PasLLMAudioMPEGLayer3ScalefactorCompress[aInfo.ScalefacCompress] shr 2;
  Slen2:=PasLLMAudioMPEGLayer3ScalefactorCompress[aInfo.ScalefacCompress] and 3;
  if aInfo.BlockType=2 then begin

   // Short blocks, three to a band: bands 0 to 5 with slen1, 6 to 11 with slen2, band 12 none. Mixed blocks: the
   // long bands 0 to 7 with slen1, then the short bands from 3 on
   Entry:=0;
   if aInfo.MixedBlock then begin
    for Index:=0 to 7 do begin
     Take(Slen1,7);
    end;
    for Index:=0 to 8 do begin
     Take(Slen1,7);
    end;
   end else begin
    for Index:=0 to 17 do begin
     Take(Slen1,7);
    end;
   end;
   for Index:=0 to 17 do begin
    Take(Slen2,7);
   end;
   while Entry<PasLLMAudioMPEGLayer3MaximumBands do begin
    aScalefactors.Values[Entry]:=0;
    aScalefactors.Positions[Entry]:=0;
    inc(Entry);
   end;

  end else begin

   // Long blocks in four groups, each taken over from granule 0 where scfsi says so; band 21 none
   for Group:=0 to 3 do begin
    if (aSCFSI and (8 shr Group))=0 then begin
     Entry:=GroupFirst[Group];
     for Index:=GroupFirst[Group] to GroupLast[Group] do begin
      if Group<2 then begin
       Take(Slen1,7);
      end else begin
       Take(Slen2,7);
      end;
     end;
    end;
   end;
   for Entry:=21 to PasLLMAudioMPEGLayer3MaximumBands-1 do begin
    aScalefactors.Values[Entry]:=0;
    aScalefactors.Positions[Entry]:=0;
   end;

  end;

 end else begin

  // MPEG-2: four partitions with slen1 to slen4 and their counts out of scalefac_compress (13818-3, 2.4.3.2); the
  // right channel of intensity stereo has a coding of its own. The largest value of a partition is an illegal
  // intensity position
  Compress:=aInfo.ScalefacCompress;
  if aIntensityChannel then begin
   Compress:=Compress shr 1;
   if Compress<180 then begin
    Range:=0;
    Slen[0]:=Compress div 36;
    Slen[1]:=(Compress mod 36) div 6;
    Slen[2]:=(Compress mod 36) mod 6;
    Slen[3]:=0;
   end else if Compress<244 then begin
    Range:=1;
    Slen[0]:=((Compress-180) mod 64) shr 4;
    Slen[1]:=((Compress-180) mod 16) shr 2;
    Slen[2]:=(Compress-180) mod 4;
    Slen[3]:=0;
   end else begin
    Range:=2;
    Slen[0]:=(Compress-244) div 3;
    Slen[1]:=(Compress-244) mod 3;
    Slen[2]:=0;
    Slen[3]:=0;
   end;
   aInfo.Preflag:=false;
  end else begin
   if Compress<400 then begin
    Range:=0;
    Slen[0]:=(Compress shr 4) div 5;
    Slen[1]:=(Compress shr 4) mod 5;
    Slen[2]:=(Compress mod 16) shr 2;
    Slen[3]:=Compress mod 4;
    aInfo.Preflag:=false;
   end else if Compress<500 then begin
    Range:=1;
    Slen[0]:=((Compress-400) shr 2) div 5;
    Slen[1]:=((Compress-400) shr 2) mod 5;
    Slen[2]:=(Compress-400) mod 4;
    Slen[3]:=0;
    aInfo.Preflag:=false;
   end else begin
    Range:=2;
    Slen[0]:=(Compress-500) div 3;
    Slen[1]:=(Compress-500) mod 3;
    Slen[2]:=0;
    Slen[3]:=0;
    aInfo.Preflag:=true;
   end;
  end;
  if aInfo.BlockType=2 then begin
   if aInfo.MixedBlock then begin
    Kind:=2;
   end else begin
    Kind:=1;
   end;
  end else begin
   Kind:=0;
  end;
  Counts:=@PartitionCounts[aIntensityChannel,Range,Kind,0];
  Entry:=0;
  for Partition:=0 to 3 do begin
   for Index:=1 to Counts^[Partition] do begin
    Take(Slen[Partition],(1 shl Slen[Partition])-1);
   end;
  end;
  while Entry<PasLLMAudioMPEGLayer3MaximumBands do begin
   aScalefactors.Values[Entry]:=0;
   aScalefactors.Positions[Entry]:=0;
   inc(Entry);
  end;

 end;
end;

function PasLLMAudioMPEGLayer3ReadHuffman(var aReader:TPasLLMAudioMPEGBitReader;const aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                          const aEnd:TPasLLMSizeInt;out aQuantized:TPasLLMAudioMPEGLayer3Quantized):TPasLLMInt32;
var Line,Table,Start,Linbits,Leaf,Width,Index,ValueX,ValueY:TPasLLMInt32;
    Values:array[0..3] of TPasLLMInt32;
    Count1:PPasLLMUInt8Array;

 // One pair of the big values with table Table
 procedure ReadPair;
 begin

  // Down the tree: 5 bits first, then as many as each inner node says
  Width:=5;
  Leaf:=PasLLMAudioMPEGLayer3HuffmanTrees[Start+TPasLLMInt32(aReader.Peek(Width))];
  while Leaf<0 do begin
   aReader.Skip(Width);
   Width:=Leaf and 7;
   Leaf:=PasLLMAudioMPEGLayer3HuffmanTrees[(Start+TPasLLMInt32(aReader.Peek(Width)))-PasLLMAudioShiftRight32(Leaf,3)];
  end;
  aReader.Skip(Leaf shr 8);

  // x and y, each with its linbits where it is 15, and its sign where it is not 0
  ValueX:=Leaf and 15;
  ValueY:=(Leaf shr 4) and 15;
  if (ValueX=15) and (Linbits>0) then begin
   inc(ValueX,aReader.Read(Linbits));
  end;
  if (ValueX<>0) and aReader.ReadBit then begin
   ValueX:=-ValueX;
  end;
  if (ValueY=15) and (Linbits>0) then begin
   inc(ValueY,aReader.Read(Linbits));
  end;
  if (ValueY<>0) and aReader.ReadBit then begin
   ValueY:=-ValueY;
  end;

 end;

begin
 FillChar(aQuantized,SizeOf(aQuantized),#0);
 ValueX:=0;
 ValueY:=0;

 // The big values in pairs, region by region
 Line:=0;
 while Line<(aInfo.BigValues*2) do begin
  if Line<aInfo.Region1Start then begin
   Table:=aInfo.TableSelect[0];
  end else if Line<aInfo.Region2Start then begin
   Table:=aInfo.TableSelect[1];
  end else begin
   Table:=aInfo.TableSelect[2];
  end;
  Start:=PasLLMAudioMPEGLayer3HuffmanTableStart[Table];
  Linbits:=PasLLMAudioMPEGLayer3HuffmanLinbits[Table];
  ReadPair;
  aQuantized[Line]:=ValueX;
  aQuantized[Line+1]:=ValueY;
  inc(Line,2);
 end;

 // The count1 region: quadruples of -1, 0 and 1 until the bits of the granule are used up. A quadruple that would
 // read beyond them is no longer one of the granule
 if aInfo.Count1Table<>0 then begin
  Count1:=@PasLLMAudioMPEGLayer3Count1TableB[0];
 end else begin
  Count1:=@PasLLMAudioMPEGLayer3Count1TableA[0];
 end;
 while ((Line+4)<=PasLLMAudioMPEGLayer3Lines) and (aReader.Position<aEnd) do begin
  Leaf:=Count1^[aReader.Peek(4)];
  if (Leaf and 8)=0 then begin
   Leaf:=Count1^[(Leaf shr 3)+TPasLLMInt32(aReader.Peek(4+(Leaf and 3)) and ((1 shl (Leaf and 3))-1))];
  end;
  aReader.Skip(Leaf and 7);
  for Index:=0 to 3 do begin
   if (Leaf and (128 shr Index))<>0 then begin
    if aReader.ReadBit then begin
     Values[Index]:=-1;
    end else begin
     Values[Index]:=1;
    end;
   end else begin
    Values[Index]:=0;
   end;
  end;
  if aReader.Position>aEnd then begin
   break;
  end;
  for Index:=0 to 3 do begin
   aQuantized[Line+Index]:=Values[Index];
  end;
  inc(Line,4);
 end;

 aReader.Position:=aEnd;
 result:=Line;
end;

procedure PasLLMAudioMPEGLayer3ReadPair(var aReader:TPasLLMAudioMPEGBitReader;const aTable:TPasLLMInt32;out aX,aY:TPasLLMInt32);
var Start,Linbits,Width,Leaf:TPasLLMInt32;
begin
 Start:=PasLLMAudioMPEGLayer3HuffmanTableStart[aTable];
 Linbits:=PasLLMAudioMPEGLayer3HuffmanLinbits[aTable];

 // Down the tree: 5 bits first, then as many as each inner node says
 Width:=5;
 Leaf:=PasLLMAudioMPEGLayer3HuffmanTrees[Start+TPasLLMInt32(aReader.Peek(Width))];
 while Leaf<0 do begin
  aReader.Skip(Width);
  Width:=Leaf and 7;
  Leaf:=PasLLMAudioMPEGLayer3HuffmanTrees[(Start+TPasLLMInt32(aReader.Peek(Width)))-PasLLMAudioShiftRight32(Leaf,3)];
 end;
 aReader.Skip(Leaf shr 8);

 // x and y, each with its linbits where it is 15, and its sign where it is not 0
 aX:=Leaf and 15;
 aY:=(Leaf shr 4) and 15;
 if (aX=15) and (Linbits>0) then begin
  inc(aX,aReader.Read(Linbits));
 end;
 if (aX<>0) and aReader.ReadBit then begin
  aX:=-aX;
 end;
 if (aY=15) and (Linbits>0) then begin
  inc(aY,aReader.Read(Linbits));
 end;
 if (aY<>0) and aReader.ReadBit then begin
  aY:=-aY;
 end;
end;

procedure PasLLMAudioMPEGLayer3Requantize(const aQuantized:TPasLLMAudioMPEGLayer3Quantized;const aCount:TPasLLMInt32;
                                          const aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                          const aScalefactors:TPasLLMAudioMPEGLayer3Scalefactors;
                                          out aSpectrum:TPasLLMAudioMPEGLayer3Spectrum);
var Entry,Line,Last,Exponent,Scalefactor,Magnitude:TPasLLMInt32;
    Gain:TPasLLMDouble;
begin
 FillChar(aSpectrum,SizeOf(aSpectrum),#0);
 Line:=0;
 Entry:=0;
 while (Line<aCount) and (aInfo.Bands^[Entry]<>0) do begin

  // The gain of the band entry in quarter steps: global gain, the gain of its window in short blocks, and its
  // scalefactor (with pretab in long blocks) at a step of 2 or 4 quarters
  if Entry<aInfo.LongBands then begin
   Scalefactor:=aScalefactors.Values[Entry];
   if (aInfo.Preflag and (aInfo.ShortBands=0)) and ((Entry>=11) and (Entry<=20)) then begin
    inc(Scalefactor,PasLLMAudioMPEGLayer3Pretab[Entry-11]);
   end;
   Exponent:=(aInfo.GlobalGain-210)-(Scalefactor shl (1+aInfo.ScalefacScale));
  end else begin
   Exponent:=((aInfo.GlobalGain-210)-(8*aInfo.SubblockGain[(Entry-aInfo.LongBands) mod 3]))-
             (aScalefactors.Values[Entry] shl (1+aInfo.ScalefacScale));
  end;
  Gain:=Ldexp(QuarterPowers[Exponent and 3],PasLLMAudioShiftRight32(Exponent,2));

  // Its lines
  Last:=Min(Line+aInfo.Bands^[Entry],aCount);
  while Line<Last do begin
   Magnitude:=abs(aQuantized[Line]);
   if Magnitude<>0 then begin
    if Magnitude>8206 then begin
     Magnitude:=8206;
    end;
    if aQuantized[Line]<0 then begin
     aSpectrum[Line]:=-(Power43[Magnitude]*Gain);
    end else begin
     aSpectrum[Line]:=Power43[Magnitude]*Gain;
    end;
   end;
   inc(Line);
  end;
  inc(Entry);

 end;
end;

procedure PasLLMAudioMPEGLayer3Stereo(const aHeader:TPasLLMAudioMPEGHeader;const aRightInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                      const aRightScalefactors:TPasLLMAudioMPEGLayer3Scalefactors;
                                      const aLeft,aRight:PPasLLMAudioMPEGLayer3Spectrum);
var MidSide:boolean;
    Entries,Windows,Entry,Window,Top,Previous,Line,Index,Width,Position,DefaultPosition,LongBound:TPasLLMInt32;
    ShortBound:array[0..2] of TPasLLMInt32;
    Bounds,Positions:array[0..PasLLMAudioMPEGLayer3MaximumBands-1] of TPasLLMInt32;
    Left,Right,Scale,LeftFactor,RightFactor:TPasLLMDouble;
begin
 MidSide:=aHeader.MidSideStereo;

 // Mid/side alone, over the whole spectrum
 if not aHeader.IntensityStereo then begin
  if MidSide then begin
   for Line:=0 to PasLLMAudioMPEGLayer3Lines-1 do begin
    Left:=aLeft^[Line];
    Right:=aRight^[Line];
    aLeft^[Line]:=(Left+Right)*OneOverSquareRoot2;
    aRight^[Line]:=(Left-Right)*OneOverSquareRoot2;
   end;
  end;
  exit;
 end;

 // Intensity stereo above the highest band in which the right channel has anything, in short bands for each window
 // by itself. The long bands of a mixed block are intensity coded only where none of its short bands has anything
 Entries:=aRightInfo.LongBands+aRightInfo.ShortBands;
 if aRightInfo.ShortBands>0 then begin
  Windows:=3;
 end else begin
  Windows:=1;
 end;
 LongBound:=-1;
 ShortBound[0]:=-1;
 ShortBound[1]:=-1;
 ShortBound[2]:=-1;
 Line:=0;
 for Entry:=0 to Entries-1 do begin
  Width:=aRightInfo.Bands^[Entry];
  for Index:=Line to Min(Line+Width,PasLLMAudioMPEGLayer3Lines)-1 do begin
   if aRight^[Index]<>0.0 then begin
    if Entry<aRightInfo.LongBands then begin
     LongBound:=Entry;
    end else begin
     ShortBound[(Entry-aRightInfo.LongBands) mod 3]:=Entry;
    end;
    break;
   end;
  end;
  inc(Line,Width);
 end;
 if (aRightInfo.LongBands>0) and (aRightInfo.ShortBands>0) then begin
  if Max(Max(ShortBound[0],ShortBound[1]),ShortBound[2])>=0 then begin
   LongBound:=aRightInfo.LongBands-1;
  end;
  for Window:=0 to 2 do begin
   ShortBound[Window]:=Max(ShortBound[Window],LongBound);
  end;
 end;
 FillChar(Bounds,SizeOf(Bounds),#0);
 for Entry:=0 to Entries-1 do begin
  if Entry<aRightInfo.LongBands then begin
   Bounds[Entry]:=LongBound;
  end else begin
   Bounds[Entry]:=ShortBound[(Entry-aRightInfo.LongBands) mod 3];
  end;
 end;

 // The positions; the topmost band has no scalefactor of its own and takes that of the band below it, where that one
 // is intensity coded, else the middle position of MPEG-1 or position 0 of MPEG-2
 for Entry:=0 to PasLLMAudioMPEGLayer3MaximumBands-1 do begin
  Positions[Entry]:=aRightScalefactors.Positions[Entry];
 end;
 if aHeader.IsMPEG1 then begin
  DefaultPosition:=3;
 end else begin
  DefaultPosition:=0;
 end;
 for Window:=0 to Windows-1 do begin
  Top:=(Entries-Windows)+Window;
  Previous:=Top-Windows;
  if (Previous<0) or (Bounds[Top]>=Previous) then begin
   Positions[Top]:=DefaultPosition;
  end else begin
   Positions[Top]:=Positions[Previous];
  end;
 end;

 // Band by band: intensity where it is above the bound and legal, else mid/side where that is on
 if (aRightInfo.ScalefacCompress and 1)<>0 then begin
  Scale:=OneOverSquareRoot2;
 end else begin
  Scale:=Power(2.0,-QuarterStep);
 end;
 Line:=0;
 for Entry:=0 to Entries-1 do begin
  Width:=aRightInfo.Bands^[Entry];
  Position:=Positions[Entry];
  if ((Entry>Bounds[Entry]) and (Position>=0)) and ((not aHeader.IsMPEG1) or (Position<7)) then begin
   if aHeader.IsMPEG1 then begin
    LeftFactor:=IntensityRatios[Position,0];
    RightFactor:=IntensityRatios[Position,1];
   end else if Position=0 then begin
    LeftFactor:=1.0;
    RightFactor:=1.0;
   end else if (Position and 1)<>0 then begin
    LeftFactor:=Power(Scale,TPasLLMDouble((Position+1) shr 1));
    RightFactor:=1.0;
   end else begin
    LeftFactor:=1.0;
    RightFactor:=Power(Scale,TPasLLMDouble(Position shr 1));
   end;
   for Index:=Line to Min(Line+Width,PasLLMAudioMPEGLayer3Lines)-1 do begin
    Left:=aLeft^[Index];
    aLeft^[Index]:=Left*LeftFactor;
    aRight^[Index]:=Left*RightFactor;
   end;
  end else if MidSide then begin
   for Index:=Line to Min(Line+Width,PasLLMAudioMPEGLayer3Lines)-1 do begin
    Left:=aLeft^[Index];
    Right:=aRight^[Index];
    aLeft^[Index]:=(Left+Right)*OneOverSquareRoot2;
    aRight^[Index]:=(Left-Right)*OneOverSquareRoot2;
   end;
  end;
  inc(Line,Width);
 end;
end;

procedure PasLLMAudioMPEGLayer3Hybrid(const aSpectrum:PPasLLMAudioMPEGLayer3Spectrum;const aInfo:TPasLLMAudioMPEGLayer3GranuleInfo;
                                      const aOverlap:PPasLLMAudioMPEGLayer3Overlap;const aSlots:PPasLLMAudioMPEGSubbandSlots;
                                      const aFirstSlot:TPasLLMInt32);
var Reordered:TPasLLMAudioMPEGLayer3Spectrum;
    Source,Target,Entry,Width,Index,Window,Subband,Boundary,AliasBoundaries,WindowType,Time,Term,Last,Active:TPasLLMInt32;
    Upper,Lower,Sum:TPasLLMDouble;
    Input,Transformed:array[0..17] of TPasLLMDouble;
    Windowed:array[0..35] of TPasLLMDouble;
    Output:TPasLLMDouble;
begin

 // Short blocks reordered: within each band from window after window to line after line, the three windows of a line
 // next to each other, so that the inverse transform of a window reads every third value
 if aInfo.ShortBands>0 then begin
  FillChar(Reordered,SizeOf(Reordered),#0);
  Source:=aInfo.LongSubbands*18;
  Target:=Source;
  Entry:=aInfo.LongBands;
  while (aInfo.Bands^[Entry]<>0) and ((Source+(aInfo.Bands^[Entry]*3))<=PasLLMAudioMPEGLayer3Lines) do begin
   Width:=aInfo.Bands^[Entry];
   for Index:=0 to Width-1 do begin
    for Window:=0 to 2 do begin
     Reordered[(Target+(Index*3))+Window]:=aSpectrum^[(Source+(Window*Width))+Index];
    end;
   end;
   inc(Source,Width*3);
   inc(Target,Width*3);
   inc(Entry,3);
  end;
  for Index:=aInfo.LongSubbands*18 to Target-1 do begin
   aSpectrum^[Index]:=Reordered[Index];
  end;
 end;

 // How many subbands carry anything: those up to the last value that is not zero, and the one above, into which the
 // alias reduction reaches; the transforms above them are silent
 Last:=PasLLMAudioMPEGLayer3Lines-1;
 while (Last>=0) and (aSpectrum^[Last]=0.0) do begin
  dec(Last);
 end;
 if Last<0 then begin
  Active:=0;
 end else begin
  Active:=Min((Last div 18)+2,PasLLMAudioMPEGSubbands);
 end;

 // Alias reduction across the boundaries of the long blocks: all of them in long blocks, none in short blocks, and
 // none in mixed blocks either, not even between their two long subbands, as the conformance references of 11172-4
 // are decoded
 if aInfo.BlockType=2 then begin
  AliasBoundaries:=0;
 end else begin
  AliasBoundaries:=Min(Active-1,PasLLMAudioMPEGSubbands-1);
 end;
 for Boundary:=1 to AliasBoundaries do begin
  for Index:=0 to 7 do begin
   Lower:=aSpectrum^[((Boundary*18)-1)-Index];
   Upper:=aSpectrum^[(Boundary*18)+Index];
   aSpectrum^[((Boundary*18)-1)-Index]:=(Lower*AliasCS[Index])-(Upper*AliasCA[Index]);
   aSpectrum^[(Boundary*18)+Index]:=(Upper*AliasCS[Index])+(Lower*AliasCA[Index]);
  end;
 end;

 for Subband:=0 to PasLLMAudioMPEGSubbands-1 do begin
  for Index:=0 to 17 do begin
   Input[Index]:=aSpectrum^[(Subband*18)+Index];
  end;

  if Subband>=Active then begin

   // Silent: only what the last granule left
   FillChar(Windowed,SizeOf(Windowed),#0);

  end else if (aInfo.BlockType<>2) or (Subband<aInfo.LongSubbands) then begin

   // A long block: the inverse MDCT of 36 outputs is a DCT-IV of the 18 values, C[m] = sum of
   // X[k]*cos(pi/72*(2m+1)*(2k+1)), unfolded: x[i] = C[i+9] for i<9, -C[26-i] for 9..26, -C[i-27] for 27..35.
   // Windowed by the block type; the lowest subbands of mixed blocks take the normal window
   if Subband<aInfo.NormalWindowSubbands then begin
    WindowType:=0;
   end else begin
    WindowType:=aInfo.BlockType;
   end;
   for Term:=0 to 17 do begin
    Sum:=Input[0]*DCTIV18[Term,0];
    for Index:=1 to 17 do begin
     Sum:=Sum+(Input[Index]*DCTIV18[Term,Index]);
    end;
    Transformed[Term]:=Sum;
   end;
   for Time:=0 to 8 do begin
    Windowed[Time]:=Transformed[Time+9]*WindowsLong[WindowType,Time];
   end;
   for Time:=9 to 26 do begin
    Windowed[Time]:=-(Transformed[26-Time]*WindowsLong[WindowType,Time]);
   end;
   for Time:=27 to 35 do begin
    Windowed[Time]:=-(Transformed[Time-27]*WindowsLong[WindowType,Time]);
   end;

  end else begin

   // Three short blocks of 12 outputs, each windowed, overlapped into the middle of the 36. Their inverse MDCT
   // likewise from a DCT-IV of 6 points: x[i] = C[i+3] for i<3, -C[8-i] for 3..8, -C[i-9] for 9..11
   FillChar(Windowed,SizeOf(Windowed),#0);
   for Window:=0 to 2 do begin
    for Term:=0 to 5 do begin
     Sum:=Input[Window]*DCTIV6[Term,0];
     for Index:=1 to 5 do begin
      Sum:=Sum+(Input[(Index*3)+Window]*DCTIV6[Term,Index]);
     end;
     Transformed[Term]:=Sum;
    end;
    Index:=6+(Window*6);
    for Time:=0 to 2 do begin
     Windowed[Index+Time]:=Windowed[Index+Time]+(Transformed[Time+3]*WindowShort[Time]);
    end;
    for Time:=3 to 8 do begin
     Windowed[Index+Time]:=Windowed[Index+Time]-(Transformed[8-Time]*WindowShort[Time]);
    end;
    for Time:=9 to 11 do begin
     Windowed[Index+Time]:=Windowed[Index+Time]-(Transformed[Time-9]*WindowShort[Time]);
    end;
   end;

  end;

  // The first half added to what the last granule left, the second half left for the next; odd subbands with every
  // odd sample inverted
  for Time:=0 to 17 do begin
   Output:=Windowed[Time]+aOverlap^[Subband,Time];
   aOverlap^[Subband,Time]:=Windowed[18+Time];
   if ((Subband and 1)<>0) and ((Time and 1)<>0) then begin
    Output:=-Output;
   end;
   aSlots^[aFirstSlot+Time,Subband]:=Output;
  end;

 end;
end;

{ TPasLLMAudioMPEGLayer3Decoder }

constructor TPasLLMAudioMPEGLayer3Decoder.Create;
begin
 inherited Create;
 fMainData:=nil;
 SetLength(fMainData,PasLLMAudioMPEGLayer3ReservoirBytes*2);
 Reset;
end;

destructor TPasLLMAudioMPEGLayer3Decoder.Destroy;
begin
 fMainData:=nil;
 inherited Destroy;
end;

procedure TPasLLMAudioMPEGLayer3Decoder.Reset;
begin
 fReservoirBytes:=0;
 fMainDataBytes:=0;
 fAudioEnd:=0;
 fDecoded:=false;
 FillChar(fOverlap,SizeOf(fOverlap),#0);
 FillChar(fSpectra,SizeOf(fSpectra),#0);
 FillChar(fScalefactors,SizeOf(fScalefactors),#0);
end;

function TPasLLMAudioMPEGLayer3Decoder.GetSpectrum(const aGranule,aChannel:TPasLLMInt32):PPasLLMAudioMPEGLayer3Spectrum;
begin
 result:=@fSpectra[aGranule,aChannel];
end;

function TPasLLMAudioMPEGLayer3Decoder.GetInfo(const aGranule,aChannel:TPasLLMInt32):PPasLLMAudioMPEGLayer3GranuleInfo;
begin
 result:=@fSide.Info[aGranule,aChannel];
end;

function TPasLLMAudioMPEGLayer3Decoder.GetMainData:PPasLLMUInt8Array;
begin
 result:=@fMainData[0];
end;

function TPasLLMAudioMPEGLayer3Decoder.Decode(const aHeader:TPasLLMAudioMPEGHeader;var aReader:TPasLLMAudioMPEGBitReader;const aDamaged:boolean):boolean;
var FrameBytes,Back,Granule,Channel:TPasLLMInt32;
    Frame:PPasLLMUInt8Array;
    Reader:TPasLLMAudioMPEGBitReader;
    Start:TPasLLMSizeInt;
    Quantized:TPasLLMAudioMPEGLayer3Quantized;
    Count:TPasLLMInt32;
begin

 // The side information
 result:=PasLLMAudioMPEGLayer3ReadSideInfo(aHeader,aReader,fSide);
 if not result then begin
  fDecoded:=false;
  FillChar(fSpectra,SizeOf(fSpectra),#0);
  exit;
 end;

 // The main data: what main_data_begin reaches back into the reservoir, then the rest of this frame, which the
 // reservoir keeps for the frames after
 FrameBytes:=Max(0,(aReader.Limit-aReader.Position) shr 3);
 Frame:=@aReader.Data^[aReader.Position shr 3];
 fDecoded:=(fReservoirBytes>=fSide.MainDataBegin) and not aDamaged;
 Back:=Min(fSide.MainDataBegin,fReservoirBytes);
 if length(fMainData)<(Back+FrameBytes) then begin
  SetLength(fMainData,Back+FrameBytes);
 end;
 if Back>0 then begin
  Move(fReservoir[fReservoirBytes-Back],fMainData[0],Back);
 end;
 if FrameBytes>0 then begin
  Move(Frame^[0],fMainData[Back],FrameBytes);
 end;
 fMainDataBytes:=Back+FrameBytes;
 if FrameBytes>=PasLLMAudioMPEGLayer3ReservoirBytes then begin
  Move(Frame^[FrameBytes-PasLLMAudioMPEGLayer3ReservoirBytes],fReservoir[0],PasLLMAudioMPEGLayer3ReservoirBytes);
  fReservoirBytes:=PasLLMAudioMPEGLayer3ReservoirBytes;
 end else begin
  if (fReservoirBytes+FrameBytes)>PasLLMAudioMPEGLayer3ReservoirBytes then begin
   Move(fReservoir[(fReservoirBytes+FrameBytes)-PasLLMAudioMPEGLayer3ReservoirBytes],fReservoir[0],
        PasLLMAudioMPEGLayer3ReservoirBytes-FrameBytes);
   fReservoirBytes:=PasLLMAudioMPEGLayer3ReservoirBytes-FrameBytes;
  end;
  if FrameBytes>0 then begin
   Move(Frame^[0],fReservoir[fReservoirBytes],FrameBytes);
  end;
  inc(fReservoirBytes,FrameBytes);
 end;
 aReader.Position:=aReader.Limit;

 // Where the reservoir does not reach back far enough, or the frame is damaged, nothing to decode
 FillChar(fSpectra,SizeOf(fSpectra),#0);
 Reader.Initialize(@fMainData[0],fMainDataBytes);
 if not fDecoded then begin
  fAudioEnd:=0;
  exit;
 end;

 // Granule by granule, channel by channel: scalefactors and Huffman codes within part2_3_length, the spectrum
 // requantized; then stereo
 for Granule:=0 to fSide.Granules-1 do begin
  for Channel:=0 to fSide.Channels-1 do begin
   Start:=Reader.Position;
   if Granule=1 then begin
    PasLLMAudioMPEGLayer3ReadScalefactors(aHeader,Reader,fSide.Info[Granule,Channel],fSide.SCFSI[Channel],
                                          aHeader.IntensityStereo and (Channel=1),fScalefactors[Channel]);
   end else begin
    PasLLMAudioMPEGLayer3ReadScalefactors(aHeader,Reader,fSide.Info[Granule,Channel],0,
                                          aHeader.IntensityStereo and (Channel=1),fScalefactors[Channel]);
   end;
   Count:=PasLLMAudioMPEGLayer3ReadHuffman(Reader,fSide.Info[Granule,Channel],Start+fSide.Info[Granule,Channel].Part23Length,Quantized);
   PasLLMAudioMPEGLayer3Requantize(Quantized,Count,fSide.Info[Granule,Channel],fScalefactors[Channel],fSpectra[Granule,Channel]);
  end;
  if fSide.Channels=2 then begin
   PasLLMAudioMPEGLayer3Stereo(aHeader,fSide.Info[Granule,1],fScalefactors[1],@fSpectra[Granule,0],@fSpectra[Granule,1]);
  end;
 end;
 fAudioEnd:=Reader.Position;

 // Main data that ran beyond what there is: the frame is damaged, and silent
 if Reader.Overrun then begin
  fDecoded:=false;
  FillChar(fSpectra,SizeOf(fSpectra),#0);
 end;

end;

procedure TPasLLMAudioMPEGLayer3Decoder.Synthesize(const aChannel:TPasLLMInt32;const aSlots:PPasLLMAudioMPEGSubbandSlots);
var Granule:TPasLLMInt32;
    Spectrum:TPasLLMAudioMPEGLayer3Spectrum;
begin
 for Granule:=0 to fSide.Granules-1 do begin
  Spectrum:=fSpectra[Granule,aChannel];
  PasLLMAudioMPEGLayer3Hybrid(@Spectrum,fSide.Info[Granule,aChannel],@fOverlap[aChannel],aSlots,Granule*18);
 end;
end;

procedure InitializeTables;
var Index,Time,Other,BlockType:TPasLLMInt32;
    Ratio:TPasLLMDouble;
begin

 // |q|^(4/3) for every value Huffman can give, and 2^(i/4) for the quarters
 for Index:=0 to length(Power43)-1 do begin
  Power43[Index]:=Power(TPasLLMDouble(Index),FourThirds);
 end;
 for Index:=0 to 3 do begin
  QuarterPowers[Index]:=Power(2.0,TPasLLMDouble(Index)/4.0);
 end;

 // Alias reduction: cs = 1/sqrt(1+c^2), ca = c/sqrt(1+c^2)
 for Index:=0 to 7 do begin
  AliasCS[Index]:=1.0/sqrt(1.0+sqr(AliasCoefficients[Index]));
  AliasCA[Index]:=AliasCoefficients[Index]/sqrt(1.0+sqr(AliasCoefficients[Index]));
 end;

 // The DCT-IV of the inverse MDCT, which is x[i] = sum of X[k]*cos(pi/(2n)*(2i+1+n/2)*(2k+1)) for n = 36 and 12:
 // cos(pi/(2n)*(2m+1)*(2k+1)) for n/2 points
 for Time:=0 to 17 do begin
  for Other:=0 to 17 do begin
   DCTIV18[Time,Other]:=cos(((pi/72.0)*((2*Time)+1))*((2*Other)+1));
  end;
 end;
 for Time:=0 to 5 do begin
  for Other:=0 to 5 do begin
   DCTIV6[Time,Other]:=cos(((pi/24.0)*((2*Time)+1))*((2*Other)+1));
  end;
 end;

 // The windows of the block types (11172-3, 2.4.3.4): normal, start, (short), stop
 for BlockType:=0 to 3 do begin
  for Time:=0 to 35 do begin
   WindowsLong[BlockType,Time]:=sin((pi/36.0)*(Time+0.5));
  end;
 end;
 for Time:=18 to 23 do begin
  WindowsLong[1,Time]:=1.0;
 end;
 for Time:=24 to 29 do begin
  WindowsLong[1,Time]:=sin((pi/12.0)*((Time-18)+0.5));
 end;
 for Time:=30 to 35 do begin
  WindowsLong[1,Time]:=0.0;
 end;
 for Time:=0 to 5 do begin
  WindowsLong[3,Time]:=0.0;
 end;
 for Time:=6 to 11 do begin
  WindowsLong[3,Time]:=sin((pi/12.0)*((Time-6)+0.5));
 end;
 for Time:=12 to 17 do begin
  WindowsLong[3,Time]:=1.0;
 end;
 for Time:=0 to 11 do begin
  WindowShort[Time]:=sin((pi/12.0)*(Time+0.5));
 end;

 // MPEG-1 intensity stereo: ratio = tan(position*pi/12), left = ratio/(1+ratio), right = 1/(1+ratio)
 for Index:=0 to 6 do begin
  if Index=6 then begin
   IntensityRatios[Index,0]:=1.0;
   IntensityRatios[Index,1]:=0.0;
  end else begin
   Ratio:=tan((Index*pi)/12.0);
   IntensityRatios[Index,0]:=Ratio/(1.0+Ratio);
   IntensityRatios[Index,1]:=1.0/(1.0+Ratio);
  end;
 end;

end;

initialization
 InitializeTables;
end.
